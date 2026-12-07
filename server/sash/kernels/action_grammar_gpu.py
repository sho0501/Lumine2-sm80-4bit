"""Optional device DFA for the six-slot action protocol.

This deliberately constrains the target distribution. It is independent of
proposal shortlists and requires an explicit ACTION_GRAMMAR=1 opt-in. Rejected
draft transitions cannot commit state. Invalid speculative suffixes receive a
finite dummy distribution; the first invalid draft has zero target probability.
"""
import json

from sash import config
import torch
import triton
import triton.language as tl


@triton.jit
def _scan(TOK, STATE, MAP, ORDINARY, TABLE, OUT,
          V: tl.constexpr, K: tl.constexpr, THOUGHT: tl.constexpr):
    state = tl.load(STATE)
    for i in tl.static_range(4):
        token = tl.load(TOK + i)
        valid_token = (token >= 0) & (token < V)
        column = tl.load(MAP + token, valid_token, other=-1)
        ordinary = tl.load(ORDINARY + token, valid_token, other=0)
        edge = tl.load(TABLE + tl.maximum(state, 0) * K + tl.maximum(column, 0),
                       (state >= 0) & (column >= 0), other=-1).to(tl.int32)
        state = tl.where((state == THOUGHT) & ordinary, THOUGHT, edge)
        tl.store(OUT + i, state)


@triton.jit
def _mask(LOGITS, STATES, MAP, ORDINARY, TABLE, OUT,
          V: tl.constexpr, K: tl.constexpr, THOUGHT: tl.constexpr,
          FALLBACK: tl.constexpr, B: tl.constexpr):
    row, block = tl.program_id(0), tl.program_id(1)
    ids = block * B + tl.arange(0, B)
    state = tl.load(STATES + row)
    column = tl.load(MAP + ids, ids < V, other=-1)
    ordinary = tl.load(ORDINARY + ids, ids < V, other=0)
    edge = tl.load(TABLE + tl.maximum(state, 0) * K + tl.maximum(column, 0),
                   (ids < V) & (state >= 0) & (column >= 0), other=-1)
    allowed = ((state == THOUGHT) & ordinary) | (edge >= 0)
    value = tl.load(LOGITS + row * V + ids, ids < V, other=-1e30).to(tl.float32)
    value = tl.where(allowed, value, -1e30)
    value = tl.where((state < 0) & (ids == FALLBACK), 0., value)
    tl.store(OUT + row * V + ids, value, ids < V)


@triton.jit
def _proposal_mask(LOGITS, TOKEN, STATE_IN, STATE_OUT, MAP, ORDINARY,
                   TABLE, OUT, SUPPORT, V: tl.constexpr, K: tl.constexpr,
                   STATES: tl.constexpr, THOUGHT: tl.constexpr, B: tl.constexpr):
    block = tl.program_id(0)
    state = tl.load(STATE_IN)
    token = tl.load(TOKEN).to(tl.int32)
    valid_token = (token >= 0) & (token < V)
    column = tl.load(MAP + token, valid_token, other=-1)
    ordinary = tl.load(ORDINARY + token, valid_token, other=0)
    edge = tl.load(TABLE + tl.maximum(state, 0) * K + tl.maximum(column, 0),
                   (state >= 0) & (state < STATES) & (column >= 0), other=-1).to(tl.int32)
    after = tl.where((state == THOUGHT) & ordinary, THOUGHT, edge)
    if block == 0:
        tl.store(STATE_OUT, after)
    ids = block * B + tl.arange(0, B)
    value = tl.load(LOGITS + ids, ids < V, other=-1e30).to(tl.float32)
    # Free thought proposals retain their original full-vocabulary q, including
    # reserved tokens that the target may reject. Only action states are masked.
    if after == THOUGHT:
        allowed = ids < V
    else:
        next_column = tl.load(MAP + ids, ids < V, other=-1)
        next_edge = tl.load(TABLE + tl.maximum(after, 0) * K + tl.maximum(next_column, 0),
                            (ids < V) & (after >= 0) & (after < STATES)
                            & (next_column >= 0), other=-1)
        allowed = (ids < V) & (next_edge >= 0)
    supported = allowed & (value != -1e30) & (value != float('-inf'))
    tl.store(OUT + ids, tl.where(allowed, value, -1e30), ids < V)
    tl.store(SUPPORT + block, tl.sum(supported.to(tl.int32)))


@triton.jit
def _proposal_empty_fallback(SUPPORT, OUT, V: tl.constexpr, N: tl.constexpr,
                             BN: tl.constexpr, FALLBACK: tl.constexpr, B: tl.constexpr):
    parts = tl.arange(0, BN)
    count = tl.sum(tl.load(SUPPORT + parts, parts < N, other=0))
    if count == 0:
        ids = tl.program_id(0) * B + tl.arange(0, B)
        # A valid, explicit point distribution even when the shortlist and DFA
        # legal set do not intersect. It is q(AE)=1, never an all-mask uniform.
        tl.store(OUT + ids, tl.where(ids == FALLBACK, 0., -1e30), ids < V)


def validate_mtp_action_grammar(enabled, action_grammar, adaptive_draft):
    if enabled and not (action_grammar and adaptive_draft):
        raise ValueError('MTP_ACTION_GRAMMAR=1 requires ACTION_GRAMMAR=1 and PHASE_ADAPTIVE_DRAFT=1')


class DeviceActionGrammar:
    def __init__(self, compiled, device='cuda', weights=None):
        self.compiled = compiled
        self.vocab = compiled.vocab_size
        self.columns = compiled.transitions.shape[1]
        self.thought = compiled.thought_state
        self.fallback = compiled.metadata['marker_ids']['<|action_end|>']
        self.table = torch.as_tensor(compiled.transitions.copy(), device=device)
        self.mapping = torch.as_tensor(compiled.token_to_column.copy(), device=device)
        self.ordinary = torch.as_tensor(compiled.ordinary_token_mask.copy(), device=device)
        self.state = torch.full((), compiled.initial_state, dtype=torch.int32, device=device)
        # Sticky diagnostic, transferred with the caller's existing acceptance
        # metadata. A set flag must abort the turn before it enters history.
        self.invalid_commit = torch.zeros((), dtype=torch.bool, device=device)
        self.initial = torch.full((1,), compiled.initial_state, dtype=torch.int32, device=device)
        # Complete sorted union of tokens legal from any non-thought grammar state
        # (including initial, action, completion, and fallback states), used for
        # exact O(U) register-resident action top-p without scanning the 248K vocab.
        self.non_thought_ids = torch.as_tensor(compiled.token_ids.copy(), dtype=torch.long, device=device)
        initial_cols = (compiled.transitions[compiled.initial_state] >= 0).nonzero()[0]
        self.initial_ids = torch.as_tensor(
            compiled.token_ids[initial_cols].copy(), dtype=torch.long, device=device
        )
        self.sparse_head = config.get_bool('GRAMMAR_SPARSE_HEAD')
        if self.sparse_head:
            if weights is None:
                raise ValueError('Sparse grammar head requires model weights')
            self.ids = torch.as_tensor(compiled.action_token_ids.copy(), dtype=torch.long, device=device)
            if getattr(weights, 'lm_head_w8', None) is not None:
                self.short_bf16 = weights.lm_head_w8.dequantize_rows(self.ids).contiguous()
            elif getattr(weights, 'weight_quant', 'fp8') == 'w4a16' or getattr(weights, 'lm_bf16', None) is not None:
                self.short_bf16 = weights.lm_bf16.index_select(0, self.ids).contiguous()
            elif weights.lm_fp8.shape[0] == self.vocab:
                self.short_w = weights.lm_fp8.index_select(0, self.ids).contiguous()
                self.short_s = weights.lm_s.reshape(-1).index_select(0, self.ids).contiguous()
            else:
                # TP2 sharded lm_head: gather the small 473-row action union from temporary CPU copy.
                lm_cpu = getattr(weights, '_lm_fp8_cpu', None)
                ls_cpu = getattr(weights, '_lm_s_cpu', None)
                if lm_cpu is None or ls_cpu is None:
                    raise ValueError('Sharded weights missing temporary _lm_fp8_cpu for sparse grammar head')
                ids_cpu = self.ids.cpu()
                self.short_w = lm_cpu.index_select(0, ids_cpu).to(device).contiguous()
                self.short_s = ls_cpu.reshape(-1).index_select(0, ids_cpu).to(device).contiguous()
                del weights._lm_fp8_cpu
                del weights._lm_s_cpu

    def reset(self):
        self.state.fill_(self.compiled.initial_state)
        self.invalid_commit.zero_()

    def scan(self, tokens):
        states = torch.empty(4, dtype=torch.int32, device=tokens.device)
        _scan[(1,)](tokens, self.state, self.mapping, self.ordinary, self.table, states,
                     V=self.vocab, K=self.columns, THOUGHT=self.thought, num_warps=1)
        return states

    def mask(self, logits, states):
        rows = logits.numel() // self.vocab
        if states.numel() != rows:
            raise ValueError('One grammar state per logit row required')
        output = torch.empty_like(logits, dtype=torch.float32)
        _mask[(rows, triton.cdiv(self.vocab, 512))](
            logits, states, self.mapping, self.ordinary, self.table, output,
            V=self.vocab, K=self.columns, THOUGHT=self.thought,
            FALLBACK=self.fallback, B=512, num_warps=4)
        return output

    def constrain(self, logits, tokens):
        states = self.scan(tokens)
        return self.mask(logits, states), states

    def constrain_proposal(self, logits, token, state_in, state_out):
        """Advance an independent proposal DFA and return its actual dense q.

        This never changes the committed target state. Thought values remain
        unchanged; action q is conditioned on the current legal intersection.
        An empty intersection or invalid prefix gets q(action_end)=1. Both the
        draft draw and exact verifier must consume this returned tensor.
        """
        if (logits.numel() != self.vocab or logits.dtype != torch.float32
                or not logits.is_contiguous() or token.numel() != 1
                or any(s.numel() != 1 or s.dtype != torch.int32 for s in (state_in, state_out))
                or any(t.device != logits.device for t in (token, state_in, state_out))):
            raise ValueError('Proposal grammar requires one contiguous FP32 full-vocabulary row and scalar states/token')
        if state_in.data_ptr() == state_out.data_ptr():
            raise ValueError('Proposal grammar input/output states must not alias')
        output = torch.empty_like(logits)
        blocks = triton.cdiv(self.vocab, 512)
        support = torch.empty(blocks, dtype=torch.int32, device=logits.device)
        _proposal_mask[(blocks,)](
            logits, token, state_in, state_out, self.mapping, self.ordinary,
            self.table, output, support, V=self.vocab, K=self.columns,
            STATES=self.table.shape[0], THOUGHT=self.thought, B=512, num_warps=4)
        _proposal_empty_fallback[(blocks,)](
            support, output, V=self.vocab, N=blocks, BN=triton.next_power_of_2(blocks),
            FALLBACK=self.fallback, B=512, num_warps=4)
        return output

    def commit(self, states, accepts):
        # Count only the consecutive accepted prefix, excluding correction/bonus.
        count = accepts.to(torch.int64).cumprod(0).sum().reshape(1)
        selected = states.gather(0, count).reshape(())
        valid = (selected >= 0) & (selected < self.table.shape[0])
        self.invalid_commit.logical_or_(~valid)
        # Never let an invalid speculative suffix become the committed prefix.
        # The caller checks invalid_commit in its existing host metadata copy;
        # preserving state here is a fail-closed guard, not recovery/continuation.
        self.state.copy_(torch.where(valid, selected, self.state))

    def project(self, hidden, tokens, weights, tp_ctx=None):
        from sash.kernels.phase_draft_head import phase_adaptive_draft_head, phase_adaptive_draft_head_bf16
        # Mixed steps retain the full head. Ordinary action-only steps load only
        # the exact grammar union; per-state legality is applied during sampling.
        full = (self.scan(tokens) == self.thought).any()
        if getattr(weights, 'lm_head_w8', None) is not None or getattr(weights, 'weight_quant', 'fp8') == 'w4a16' or getattr(weights, 'lm_bf16', None) is not None:
            full_head = weights.lm_head_w8 if getattr(weights, 'lm_head_w8', None) is not None else weights.lm_bf16
            if hidden.dtype == torch.float16:
                # Pre-Ampere (SM75) FP16 path: the phase draft head kernel
                # requires BF16 activations, so compute the same projection
                # with plain FP32 torch ops (graph-safe: no host sync, the
                # reasoning/action choice is made with torch.where).
                return _project_head_fp16_torch(
                    hidden, full_head, self.short_bf16, self.ids, full)
            return phase_adaptive_draft_head_bf16(
                hidden, full_head, self.short_bf16, self.ids, full).bfloat16()
        if tp_ctx is not None:
            v_half = weights.lm_fp8.shape[0]
            rows = hidden.shape[0] * hidden.shape[1]
            if tp_ctx.rank == 0:
                out = phase_adaptive_draft_head(
                    hidden, weights.lm_fp8, weights.lm_s, self.short_w, self.short_s,
                    self.ids, full, vocab_size=self.vocab,
                ).bfloat16()
                tp_ctx.gather_vocab_half_bf16(out, rows, v_half, pred_flag=full)
                return out
            half = phase_adaptive_draft_head(
                hidden, weights.lm_fp8, weights.lm_s, self.short_w, self.short_s,
                self.ids, full, vocab_size=self.vocab, compact_reason_out=True,
            ).bfloat16()
            tp_ctx.gather_vocab_half_bf16(half, rows, v_half, pred_flag=full)
            return half
        return phase_adaptive_draft_head(
            hidden, weights.lm_fp8, weights.lm_s, self.short_w, self.short_s,
            self.ids, full).bfloat16()


def _project_head_fp16_torch(hidden, full_head, short_w, short_ids, full):
    """FP16 (pre-Ampere) equivalent of phase_adaptive_draft_head_bf16 as
    called from project(): FP32 output [rows, vocab] filled with -1e30,
    shortlist columns from the shortlist head in action phase, and the
    full head everywhere in reasoning phase (temperatures are 1.0 at
    this call site, so no scaling applies)."""
    x16 = hidden.reshape(-1, hidden.shape[-1])
    rows = x16.shape[0]
    if hasattr(full_head, "weight_int8"):
        w_int8 = full_head.weight_int8
        w_scale = full_head.weight_scale.reshape(-1, 1)
        vocab = int(w_int8.shape[0])
    else:
        w_int8 = None
        w_scale = None
        vocab = int(full_head.shape[0])
    try:
        capturing = torch.cuda.is_current_stream_capturing()
    except Exception:
        capturing = False
    dense = None
    if w_int8 is not None:
        dense = _dense_head_fp16(full_head, w_int8, w_scale, capturing)
    if not capturing:
        # Eager path: only compute the side the phase actually needs.
        if bool(full):
            if dense is not None:
                return (x16 @ dense.t()).float().reshape(
                    *hidden.shape[:-1], vocab)
            return _full_head_logits_fp16(x16, full_head, w_int8, w_scale,
                                          vocab).reshape(
                                              *hidden.shape[:-1], vocab)
        out = torch.full((rows, vocab), -1.0e30,
                         dtype=torch.float32, device=x16.device)
        out[:, short_ids] = (x16 @ short_w.to(x16.dtype).t()).float()
        return out.reshape(*hidden.shape[:-1], vocab)
    # Graph capture: no host sync on `full`; compute both sides and select
    # on-device.  With the cached dense head the full side is one GEMM;
    # without it (never warmed) fall back to the chunked dequantisation.
    out = torch.full((rows, vocab), -1.0e30,
                     dtype=torch.float32, device=x16.device)
    out[:, short_ids] = (x16 @ short_w.to(x16.dtype).t()).float()
    if dense is not None:
        full_logits = (x16 @ dense.t()).float()
    else:
        full_logits = _full_head_logits_fp16(x16, full_head, w_int8, w_scale,
                                             vocab)
    out = torch.where(full, full_logits, out)
    return out.reshape(*hidden.shape[:-1], vocab)


def _dense_head_fp16(full_head, w_int8, w_scale, capturing):
    """Persistent FP16 dequantisation of the W8 lm_head, cached on the
    head object.  The chunked path re-dequantises ~390 MB of int8 weights
    on every call; inside the captured decode graph that cost ~50 ms per
    replay in elementwise copy/multiply kernels.  The dense copy is
    ~780 MB (built chunk-wise) and turns later projections into a single
    cuBLAS GEMM.  Returns None while capturing if not built yet; engine
    warmup projects eagerly before capture, so the cache exists by then.
    """
    dense = getattr(full_head, "_fp16_dense_cache", None)
    if dense is not None:
        return dense
    if capturing:
        return None
    vocab = int(w_int8.shape[0])
    dense = torch.empty((vocab, int(w_int8.shape[1])),
                        dtype=torch.float16, device=w_int8.device)
    for s in range(0, vocab, 16384):
        e = min(s + 16384, vocab)
        dense[s:e] = w_int8[s:e].to(torch.float16) * w_scale[s:e]
    full_head._fp16_dense_cache = dense
    return dense


def _full_head_logits_fp16(x16, full_head, w_int8, w_scale, vocab):
    """Full-vocab head logits in FP32, computed in vocab chunks so the
    dequantised 151936 x 2560 head is never materialised at once (a 16 GB
    card cannot spare ~1.6 GB next to the resident weights and KV)."""
    out = torch.empty((x16.shape[0], vocab), dtype=torch.float32,
                      device=x16.device)
    for s in range(0, vocab, 16384):
        e = min(s + 16384, vocab)
        if w_int8 is not None:
            w_chunk = (w_int8[s:e].to(x16.dtype)
                       * w_scale[s:e].to(x16.dtype))
        else:
            w_chunk = full_head[s:e].to(x16.dtype)
        out[:, s:e] = (x16 @ w_chunk.t()).float()
    return out


def make_grammar(model_path, vocab, weights):
    from sash.protocol.action_grammar import build_from_tokenizer
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    table = build_from_tokenizer(tokenizer, vocab_size=vocab)
    print('[Action grammar] ' + json.dumps({k: table.metadata[k] for k in
          ('state_count', 'column_count', 'action_union_count', 'policy', 'tokenizer_sha256')}), flush=True)
    return DeviceActionGrammar(table, weights=weights)
