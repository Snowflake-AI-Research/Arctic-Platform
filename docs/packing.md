# Packing

One packer for every training path: SFT and RL, with and without sequence parallelism. Code: `arctic_platform/common/packing/`. DSS imports this package and keeps no copy of its own.

## Why it is its own package

Every training path needs this, and all of them have to agree on where a row begins and ends, so there is one contract in one place. A per-path packer would put two answers to that question in the tree, and they would first disagree at a model call, far from the edit. Dispatch and the worker sit on opposite sides of the wire and call the same functions, so entry points take their inputs as arguments rather than reading a process group or a config.

`IGNORE_INDEX` is defined here and re-exported by `arctic_platform.model.implementations.gpu.packing`, so the label padding the packer writes and the value a loss path or fused lm_head reads back cannot drift apart.

## Contract

| Step       | Function                                                               | Shape                                       |
| ---------- | ---------------------------------------------------------------------- | ------------------------------------------- |
| Plan       | `token_budget_groups(valid_lengths, max_tokens_per_mb)`                | rows -> groups of row indices               |
| Schedule   | `plan_calls(shard_lengths, max_tokens_per_mb, ...)`                    | every shard's rows -> its `PlannedCall`s    |
| Pack       | `pack_microbatch(data)`                                                | `[B, S]` -> `[1, T]` + `PackMetadata`       |
| Pad        | `pad_packed_microbatch(packed, metadata, multiple)`                    | `[1, T]` -> `[1, T']`, `T' % multiple == 0` |
| Split      | `token_shard(packed, metadata, shard_count, shard_index)`              | `[1, T']` -> `[1, T'/shard_count]`          |
| Boundaries | `window_cu_seqlens(metadata, shard_count, shard_index)`                | window -> one varlen segment per packed row |
| Restore    | `window_row_pieces(...)` / `unpack_output(...)`                        | one window -> row pieces / a call -> rows   |

`split_groups_to_count(groups, valid_lengths, target_count)` raises a plan to a given number of calls by splitting its widest groups; `token_budget_microbatch_groups(batch, max_tokens_per_mb, min_groups)` is a batch-level convenience that reads the lengths off a batch, applies both, then `costliest_first`. Tests use it as a dispatch oracle; dispatch itself calls the three steps.

`token_budget_groups` and `split_groups_to_count` return groups in ascending row order. `costliest_first(groups, valid_lengths, max_tokens_per_mb)` turns a plan into an execution order: costliest call first, scored as tokens plus `sum(len**2) / max_tokens_per_mb`, ties kept in first-row order. Each call ends at a collective that spans DP shards, so call `k` costs the slowest shard's `k`-th call; ordering every shard by cost lines those calls up, where row order pairs one shard's long call with another's short one. Apply it after `split_groups_to_count`, which re-sorts by row. A shard short of the call count pads by repeating its last call, which is then its cheapest.

Sequence parallelism runs this same table with `shard_count = sp_size`. The DSS `docs/sequence_parallelism.md` covers the schedule that drives it.

Invariants to preserve:

- A plan reads only row token counts (and, for prefix sharing, prompt groups and shared lengths derived from the shard), so every rank derives the same plan from the same shard without communicating.
- One call count covers a whole request, because a rank entering a call after its peers have returned waits in a collective alone. A shard that needed fewer calls is raised to the count by splitting groups (`split_groups_to_count`) rather than by adding calls with no tokens in them; a shard with fewer valid rows than the count comes back short (a row with no valid tokens is never split off into a call of its own) and its worker pads with zero-loss repeats.
- Concatenating a call's windows in index order reproduces the packed call. SP attention relies on that when it rebuilds varlen boundaries from gathered `position_ids`.
- `shard_count == 1` is the single-shard case, not a bypass: non-SP training runs the same table, with the one window covering the whole packed call.
- Token validity comes from `position_ids` unless an `attention_mask` is present. Requests normally ship positions only. `token_validity_mask` is the single answer to it: DP balancing measures its rows with the same function, so a row cannot be assigned to a rank as one length and then billed to that rank's token budget as another. A batch that states neither signal is refused here, because a packed call built from guessed lengths puts pad tokens through the model; balancing, whose assignment is only a heuristic, falls back to a proxy instead.
- A window's varlen boundaries hold one segment per packed row, empty for rows the shard does not reach, because loss reductions weight per rollout and index those segments by row. Tail padding joins the last segment: its `IGNORE_INDEX` labels and zero weight contribute nothing, and the boundaries still cover the window exactly.
- Anything aligned against a token's neighbour -- a shift, a roll -- happens before packing. After packing, a row's neighbour is the next row.
- A `ROW_BROADCAST_KEYS` leaf (`sampler_kl_weights`) may arrive as one value per row, `[B]`; packing writes that value on each of the row's tokens. It cannot wait for the loss: a window can hold as many tokens as rows, and then its 1-D leaves no longer say which they count.

## Multimodal positions

Qwen vision-language models rotate each token by temporal, height and width positions (M-RoPE). `mrope_position_ids(mm_token_type_ids, cu_seqlens, spatial_merge_size=..., image_grid_thw=..., video_grid_thw=...)` builds them for a packed call as `[4, 1, T]`:

- Channel 0 is the plain text position, `0 .. len - 1` within each packed row. `cu_seqlens_from_position_ids` reads a 3-D tensor's channel 0, so varlen boundaries still derive from the positions.
- Channels 1-3 are temporal, height and width. Text advances all three together; a run of image tokens lays out its merged patch grid from the current position, and the text after it resumes at the current position plus the grid's largest side. A video is `t` frames of `[1, h, w]`, each placed like an image.
- Each row restarts at 0, so a packed row gets the positions it would get alone. Tail padding is 0 on every channel. A media run may not cross a row boundary, and every grid row must be used.

Token types are 0 text, 1 image, 2 video; grids are `[t, h, w]` in patches before the spatial merge, in packed order. An image grid has `t == 1`; one with another `t` is refused.

## Media

A batch carries each media kind as three top-level leaves, named by the model's media spec (below). For Qwen-VL, images are `pixel_values` (`[patches, patch_dim]`, every image's patches concatenated), `image_grid_thw` (`[images, 3]`) and `image_row_ids` (`[images]`, the row each image belongs to, non-decreasing), and video is `pixel_values_videos`, `video_grid_thw` and `video_row_ids`. Image `i` owns `prod(grid_i)` consecutive patches and the spec's `item_tokens` of its grid (Qwen-VL: `prod(grid_i) / merge**2`) consecutive tokens of its row. Code: `media.py`.

These leaves are matched by the spec's keys, never by shape. Their leading dimension counts patches or images, so the row and token rules above would mis-slice them whenever a count happened to equal the row count or the token width. So every entry point that can meet media takes the model's spec as `spec=`, and a batch carrying a leaf of any registered spec without one is refused.

- `select_rows(..., spec=..., spatial_merge_size=...)` moves each row's media with it and renumbers the row ids to the new order.
- `pack_microbatch(data, spec=..., spatial_merge_size=...)` checks the media against the rows and passes it through: packing keeps rows in order, so a row id still names its row in the packed call.
- `pad_packed_microbatch(..., spec=...)` leaves media alone.
- `token_shard(..., spec=..., spatial_merge_size=...)` gives each window every image or video whose tokens sit inside it, whole (a vision tower encodes complete items, and the window holds all of the item's placeholder tokens). What happens to an item whose tokens straddle a window boundary is the spec's `items_may_cross_windows`. Where it is false (every Qwen-VL entry, and the default), the straddle is refused with a `MediaStraddleError`, naming the item, its token span and the boundary, on every window of the call: each window would otherwise get all its pixels but only part of its tokens. A caller avoids that straddle by moving the boundary off the item: pad or reorder the text before it. Where it is true (Inkling 2), the straddle is accepted: each window gets, whole, every item any of whose tokens it holds, and `<kind>_window_token_offset` (`window_offset_key`, `[1]`) says how many tokens of its first item sit before the window (0 when that item starts inside), so the model encodes the whole item and keeps only the outputs at the window's own tokens. Locating the tokens takes the packed `mm_token_type_ids` and the merge size, so a call carrying media must pass both; an image whose tokens are not in its own row, or grids that disagree with the token count, are refused.
- Multimodal `[4, 1, T]` `position_ids` are padded with zeros and cut on their token axis like any token leaf, so gathering the windows' positions still rebuilds the call's boundaries.

Media leaves ride at the top level only; one inside `context` is refused.

`check_media` is the one check of a media batch, and `select_rows`, `pack_microbatch`, `media_token_spans` and `token_shard` (`window_media`) all run it first, so each takes the merge size along with the spec when the batch carries media. Grids and row ids have to be integer tensors; every grid size at least 1; `h` and `w` divisible by the merge size; an image grid one frame (`t == 1`, as processors emit it, so the M-RoPE layout matches Hugging Face's); and an item at most `2**31 - 1` patches (`MAX_ITEM_PATCHES`, checked in Python ints, so no product wraps). Row ids have to name rows of the batch or call, in order, and the values have to hold exactly the patches the grids describe, no fewer and no more. `mrope_position_ids` runs the same grid check (`check_grid_thw`) on its grids.

### Media spec per model

`media_spec_for(model_type)` (`media_spec.py`) returns the `MediaSpec` that states one model family's layout, or `None` for a model with no registered media. Packing reads the layout from it and nowhere else:

- `kinds` / `modalities` / `keys`: the media the model takes, each a `MediaKind` with its values, grid and row-id leaf names and its token type, and the set of all those leaf names;
- `placeholder_ids(config)`: `{modality: token id}` read from the model config (Qwen-VL: `image_token_id`, `video_token_id`, top-level or under `text_config`);
- `spatial_merge_size(config)`: the vision tower's merge factor (Qwen-VL: `vision_config.spatial_merge_size`);
- `position_ids(media, mm_token_type_ids, cu_seqlens, spatial_merge_size)`: the packed call's position ids (Qwen-VL: `mrope_position_ids` over the call's image and video grids);
- `item_tokens(grid_thw, spatial_merge_size)`: each item's token count, `[items]` from `[items, 3]` grids; a video's split evenly over its `t` frames. Defaults to `merged_item_tokens`, `t * h * w / merge**2`.
- `position_kind`: `"mrope"` (`[4, 1, T]`, the default) or `"1d"` (`[1, T]`, an arange per packed row, media tokens taking ordinary sequential positions). An already-packed call with media has to carry positions of the spec's kind: `[4, 1, T]` for `"mrope"`, `[T]` or `[1, T]` integers for `"1d"`. `[1, T]` positions are padded and windowed like any token leaf;
- `pixel_row_width`: the values per pixel row (`values.shape[1:]` multiplied out) when the model fixes it; `check_media` refuses rows of another width. None leaves it unchecked;
- `name`: the model type, named in the spec's refusals; `bytes_processor`: builds an item from its encoded bytes without vLLM (`MediaPreprocessor`).

`registered_media_keys()` and `registered_media_kinds()` are the leaves and kinds of every registered spec, for code that has to recognize a media leaf without a model's spec in hand, e.g. to refuse one nested in a sub-dict.

The Qwen-VL entry is registered for `qwen4_exp`, `qwen3_5`, and `qwen3_5_moe`: `qwen4_exp` and `qwen3_5_moe` run on their Arctic modeling and `qwen3_5` runs on transformers' `Qwen3_5ForConditionalGeneration` (loaded via `AutoModelForImageTextToText` in the `huggingface` loader), each reading `[4, B, T]` M-RoPE `position_ids` and both `pixel_values` and `pixel_values_videos`. `cosmos3_omni` is registered on transformers' own forward, for the Cosmos3 reasoner checkpoint: it has no Arctic modeling, and transformers' `Cosmos3OmniForConditionalGeneration` is a `Qwen3VLForConditionalGeneration` with nothing added, whose language model, `Qwen3VLTextModel`, reads `[4, B, T]` positions as a text row over three M-RoPE rows. Other Qwen vision-language model types (`qwen3_vl`, `qwen3_vl_moe`) are left out for their own change. The Inkling 2 entry is registered for `inkling2`: its spec takes images only, and video is served as timestamped frames (each frame its `<{t:.1f} seconds>` text then one image; nothing video-shaped reaches the model), each image cut into 40x40 tiles with no resize, one token per tile in raster order. Its `image_grid_thw` is `[1, ceil(H / 40), ceil(W / 40)]` counted in tokens, so `item_tokens` is `t * h * w` and the merge size is 1; `pixel_values` is `[tokens, 4800]` or `[tokens, 40, 40, 3]`; the placeholder is the config's `image_token_id` (top level or `text_config`, else the processor's 200054), one per token; in a training batch each image is its `<|content_image|>` marker (200005) then its pads, `200005, 200054 x t*h*w`, and a sampling prompt sends the marker alone, which the engine expands to the same ids (`media_spec.py`); positions are `"1d"`. Its images sent as bytes are tiled on CPU (`tiles.py`). A family with another layout adds its own with `register_media_spec(model_type, spec)`; a model type registered twice is refused.

A caller that places media for a model takes its spec from the model's `model_type` (`media_spec_for`), passes it to the helpers above, and checks each item's tokens with `media_token_spans`; `media_spec_for` gives None for a model type with no spec.

`run_pipeline` takes its media kinds, merge factor and position ids from the spec of the engine's `model_type`. A model type with no spec gets `pixel_values` and `image_grid_thw` as sent, with no M-RoPE positions or row ids, and any other media key is refused for it. `mm_token_type_ids` is read to build the positions and is not forwarded to the model. When `run_pipeline` puts several rows in one call itself, a model that reads packed row boundaries (`qwen4_exp`, `qwen3_5`, whose GatedDeltaNet otherwise carries state from one row into the next) also gets `cu_seq_lens_q` / `cu_seq_lens_k`, `max_length_q` / `max_length_k` and `seq_idx`; its vision tower does not.

### Media under context parallelism

A job that takes media says so once, when it builds its engine, alike on every rank: `initialize_training_engine(media_job=True)` (the on-prem worker reads `ds_worker_config["media_job"]`), or `set_media_job(engine, True)` for an engine built otherwise. Only then does a model with `DummyVisionForwardMixin` (`qwen4_exp`, `qwen3_5`, `qwen3_5_moe`) run its dummy vision forward on a text-only microbatch, after the token embedding as the real vision path does, which keeps ZeRO's gradient buckets in step across ranks whose microbatches differ in media. A job that sets nothing trains text-only as before. `run_pipeline` refuses `media_job` on `meta`: the flag is the job's, not a call's.

On-prem training rejects media sent to a text-only job. Video pruning is unsupported for training; set the sampling engine's `video_pruning_rate` to `0` when using its videos for training.

A media call is sharded for CP by window: `token_shard` gives each rank its window with the whole media items in it; an item that straddles windows is refused, or, for a spec with `items_may_cross_windows` (Inkling 2), given whole to every window it touches. A caller's data plane does the windowing; `run_pipeline` forwards a windowed call as it comes, and the Qwen3.8 CP wrapper (`qwen38/context_parallel.py`) runs it as it does a text-only call.

## Cost

One index and one kernel per tensor, not per row. `packed_token_index(valid_lengths, cu_seqlens, sequence_length)` gives every packed token's position in the flattened `[B * S, ...]` batch; packing is an `index_select` against it and unpacking an `index_copy_`, for any trailing shape and any number of leaves. The index is built once per call and reused for every leaf, so cost tracks tokens rather than rows: on an H200, packing six `[B, S]` leaves plus a `[B, S, 512]` leaf takes 0.36 ms at 8, 32 and 128 rows.

Two rules keep it there:

- Read tensor contents into Python once per call, never once per row. A `.item()` inside a row loop blocks the host on the accelerator every iteration: at 128 rows that is 27.6 ms instead of 0.36.
- Rewrite a batch through `map_batch_values`, which walks sub-dicts and so reaches RL's `context` leaves as well as the top-level inputs. Every rewrite here goes through it -- packing, padding, window slicing, and `select_rows`, which takes a group's rows out of a shard. A rewrite that misses `context` leaves two token widths in one batch, which passes dispatch and fails at the model call.

## Prefix sharing

Rows that share a prompt can share one packed copy of it. `PackedLayout.build(attention_mask, groups, shared, position_ids, input_ids=...)` takes the row plan as prompt groups plus, per group, how many valid tokens to store once. Each group's prefix becomes a root segment, gathered from the group's first row, and every row's remainder becomes a continuation that attends to its root's K/V as well as its own tokens. `pack_with_layout(data, layout)` packs a batch with that layout, and `layout.unpack(packed)` returns every row with its prefix.

A model call runs inside `using_layout(model, layout)`, which stashes the layout on every submodule. Mixers read their boundaries from the stash rather than from `position_ids == 0`, since a continuation's positions do not restart at 0. A call holds one of three kinds of layout:

- `None`: every mixer keeps its stock path. Like a model with no layout, Arctic-Platform and Hugging Face attention under it run only while no sharing context is active (eager attention bypasses `transformers`' attention registry, so nothing guards it).
- Unshared: every row is its own root (`unshared_groups(B)`). The call packs as `pack_microbatch` does. Arctic-Platform flash attention uses the `cu_seqlens` its model passes, as with no layout. `cu_seqlens_from_position_ids` (for the layout's own positions), Arctic-Platform SDPA and the SP=1 GatedDeltaNet adapter (when the call is exactly the layout's tokens) read the layout's segments; Hugging Face attention still reads boundaries from positions that restart at 0, as it does for any packed batch.
- Sharing: at least one group of two or more rows has `shared > 0`. `has_sharing` is computed per call: a call whose groups are all singletons is unshared.

Sharing is fail-closed:

- `build` refuses a group whose rows disagree on the prefix's `input_ids` or `position_ids`, and `pack_with_layout` refuses an `attention_mask` or `position_ids` that is not the one the layout was built from, and, under a sharing layout, `input_ids` or `inputs_embeds` that differ across rows on a shared cell. Router-replay ids that disagree on a group's prefix turn that group's sharing off.
- `pack_with_layout` refuses a loss that would read a shared logit, which one packed position computes for every row of its group. Loss masks (`LOSS_WEIGHT_KEYS` and any other `[B, S]` key ending in `_mask`) are in the predict-next frame and must be zero there. A mask of another shape, such as a response-only `[B, R]`, is neither checked nor packed. Scored `labels` are checked at the logit that scores them, so a sharing call with labels passes `label_shift`: `1` for Hugging Face labels, where logit `t - 1` scores `labels[t]` (SFT), and `0` for labels already aligned to their logit. A call with `loss=True` must carry a mask or labels.
- `pack_with_layout` refuses a batch carrying media leaves (`pixel_values` and the other keys of a registered media spec): their leading dimension counts patches or images, and a layout does not renumber their row ids. Use `pack_microbatch` for a media batch. A sharing layout also refuses `action_masks`, whose flat positions assume rows packed back to back.
- `using_layout` refuses a sharing layout unless every sequence mixer supports continuation (flash-attn 2 >= 2.1, FA3, or FA4 with a varlen backward, or GatedDeltaNet below) and an MoE model has an explicit router-replay decision. Hugging Face attentions are registered by class name with `register_hf_prefix_attention`. Arctic-Platform attention inside a transformers `PreTrainedModel` shares only if that model is registered as verified end to end (`register_prefix_sharing_model`; today the custom Qwen3.5-MoE). A plain `nn.Module` harness around Arctic-Platform attention is not checked against the registry.
- `agg_loss` refuses any `loss_agg_mode` but token-mean while a sharing layout is active, and sequence-level importance sampling (`importance_sampling_level="sequence"`) refuses too, as does every other per-sequence reduction over `cu_seqlens` (ratio-mask sequence statistics, ECHO observation counts): they sum over the caller's `cu_seqlens` segments, which a layout does not tie to loss rows.
- `using_layout` refuses a model with a `torch.compile`'d module (`Module.compile` or `torch.compile(module)`), under any non-`None` layout: a compiled graph can replay another call's segments. Pass the compiled wrapper to `using_layout`: compiling the original module with `torch.compile(model)` and passing the original is not detected.
- GatedDeltaNet continues a root in two parts. The causal conv gets the root's last `kernel_size - 1` prefix inputs prepended to each continuation, and the gated delta rule runs the roots with `output_final_state=True`, then each continuation from its root's fp32 state. It needs causal-conv1d's `causal_conv1d_fn` with `seq_idx` and FLA's chunked rule with `initial_state` (the `[gdn]` extra pins the verified releases), and every shared root to hold a multiple of 64 tokens (the rule's chunk size), and at least `kernel_size - 1`. Hugging Face models get the adapter at load (`apply_gated_delta_net_prefix_continuation`); without a stash it runs the stock forward. A text-only call under an unshared layout also runs the stock forward unless the call is exactly the layout's `[1, num_tokens]` tokens with no cache and the installed kernels could continue a root (`cu_seqlens`, `seq_idx`).
- Multimodal checkpoints do not share yet: `load_huggingface` builds the Qwen3.5 / Qwen3.5-MoE checkpoints as `ForConditionalGeneration`, and their vision tower's attention (`Qwen3_5VisionAttention`) has no prefix-continuation path, so `using_layout` refuses a sharing layout for them. Text-only classes (Qwen3-Next, a Qwen3.5 text model) share. Skipping the vision tower is follow-up work.
- Code with no stash that reads boundaries while a sharing context is active (another model's attention, `position_ids == 0` helpers) raises instead of reading another call's segments.

Context rules:

- Keep the context open through backward. The prefix gather runs again in activation-checkpoint recompute. After the context exits, non-reentrant recompute raises, while reentrant recompute drops the gather and returns finite, wrong gradients; `unpack`'s backward hook raises only when the loss flows through `unpack`.
- One thread holds contexts at a time, and no other thread may run a model forward while one is active: code with no module to read, such as `cu_seqlens_from_position_ids`, would hand it the active call's segments.
- Contexts nest on that thread over disjoint modules, or with the same layout (or its `.to()` copy). A different layout on a module another active context holds raises, since the outer call's backward or recompute would read the inner layout. Contexts exit innermost first. Every model that runs while a sharing context is active needs its own `using_layout` (an unshared layout is fine). It must also read its boundaries from that stash: the Arctic-Platform models that derive them with `get_cu_seqlens_from_position_ids` (Qwen3-MoE, GLM-4-MoE, MiniMax-M2, NemotronH, AFMoE) do not, and raise when two layouts are on the stack, so run those calls one after the other. Enter `using_layout` on the whole model: on a submodule, the verified-model check sees only that submodule.
- Under sequence parallelism the layout describes the whole call, not a rank's window. The prefix gather runs where a mixer sees the whole packed sequence for its local heads: after the all-to-all in DeepSpeed's Hugging Face Ulysses attention (registered through `register_hf_ulysses`), in the custom Qwen3.5-MoE's Ulysses attention, and in the head-parallel GatedDeltaNet. Each rank's token count is checked against the layout after the exchange.
- Padded calls cannot run inside a sharing context yet. Hugging Face attention under an unshared layout reads its own `position_ids` and is not checked.

### Planning calls

`plan_calls(shard_lengths, max_tokens_per_mb, shard_prompt_groups=..., shard_shared=..., min_calls=...)` plans one request's model calls for every DP shard at once, as a pure function of row lengths, prompt groups and each group's shared length, so every rank derives the same plan without communicating. `plan_shard_calls` plans one shard, and `schedule_calls` pads a shard's calls to a count and marks the last as the gradient-accumulation boundary. `shared_lengths(first_weighted, prompt_groups, chunk=..., min_shared=...)` gives each group's shared length: the smallest first loss-weighted position of its rows, rounded down to `chunk` and zero below `min_shared`.

- Without sharing the plan is `token_budget_microbatch_groups`'s, except that a row with no valid tokens never gets a call of its own. It rides in another call as `empty_rows`: `rows` and `groups` hold only the rows to pack, so `local_groups()` goes straight to `PackedLayout.build`, and the executor leaves an empty row's outputs at the pad value.
- With sharing, a call is billed its unique tokens: a group costs `shared + sum(len - shared)`. A group over the budget is cut into fragments, and every fragment holds its own copy of the root, billed again, because a continuation needs its root's keys and recurrent state in the same call. A root longer than the budget leaves the group unshared.
- Every shard gets the largest call count any shard needs (or `min_calls`). A shard short of it splits: its costliest call gives up its largest unit, or, holding a single shared group, cuts it into pieces of about equal length, each with its own root. When nothing can split, the schedule pads by repeating the last call with `is_padding` set.
- With no budget (`max_tokens_per_mb=None`) every shard gets exactly `min_calls` token-balanced calls, the gradient-accumulation count. While the widest call is wider than the widest call of the same rows balanced unshared, its largest shared group is halved (each half keeps its own root), so sharing never makes a call wider than the unshared split.
- `prefix_sharing_alignment(model)` combines what each GatedDeltaNet mixer advertises through `PREFIX_ALIGNMENT_ATTR`: the least common multiple of the chunks and the largest minimum. Pass them to `shared_lengths` so a planned root is always a multiple of 64 and at least `kernel_size - 1`, which the per-layout GatedDeltaNet checks require.
- `common/call_plan.py` turns a request into those inputs. A call's budget is the job's `mb_spec.max_tokens_per_mb`, else the request's `max_token_len_per_gpu`, else none; the bundled verl and TRL clients send `max_token_len_per_gpu` on every request (TRL's defaults to 4096), so without a job budget their calls are sized by it rather than by `gradient_accumulation_steps`, and a `gradient_accumulation_steps` above 1 is logged as unused. Budgets must be positive integers; a fractional one is refused rather than truncated. Row lengths come from `token_validity_mask`: the attention mask, else the positions. A group's shared length is also capped by the tokens its rows agree on (`input_ids`, `position_ids`, `inputs_embeds`, and `routed_experts` where the shard carries them) and by one short of its shortest row, so every row keeps a continuation. Replayed routes reach the worker after the plan is made; a group whose routes differ there would be unshared and pack more tokens than its call was billed, so the worker refuses that call instead of running it over the budget. A shard with media leaves or multi-axis (M-RoPE) `position_ids` shares nothing. A request that arrives packed (`cu_seqlens` on its meta) is refused.
- A row's read positions come from its loss masks (any `[B, S, ...]` mask; a cell counts if any of its entries is nonzero), one before its first scored `labels` cell, and verl's `prompts` (only where they are the leading columns of `input_ids`, as verl sends them; a zero-width `prompts`, as TRL sends, counts as none); a batch with none of these shares nothing. A shard with no row that has valid tokens is refused, since it has no call to run in step with its peers; DP balancing can produce one when a request's all-pad rows land together, and the request then fails rather than running a call with nothing in it.

## What a worker receives

Its window of each packed call, plus metadata. No token rows: carrying those beside the windows would put every token on the wire twice. For an RL shard of seven `[B, S]` leaves at `sp=2`, the rows would be 53% of the payload when they are full and 69% when they are half padding, since packing drops the padding and a row chunk keeps it.

The metadata:

- `mb_groups`, the row plan: which rows each call holds, in order. Row-aligned inputs are validated against it, so nothing needs a token tensor to count rows.
- `pack_meta`, one `PackMetadata` per call, which turns a returned window back into rows.
- The shard's `[rows, sequence]` shape, for logging and for shaping degenerate replies.
- The SFT request config. Fractional token weighting and pre-shifted labels are properties of the whole batch, so a rank holding windows cannot derive them. The head states both before sharding, and a batch without the config is rejected by the model-call schedule check.
- Row-aligned lists the worker projects onto its own window (action masks, router-replay ids), and per-row tensors, which are not token data.

A worker answers with row pieces: `window_row_pieces` cuts its window at the row boundaries, and the driver concatenates each row's pieces across the siblings. `unpack_output` is the other direction of the same map -- a whole packed call back to `[B, S]` rows -- so reading a shard's rows means concatenating its siblings' windows and unpacking the result. A sharded model call rests on that same concatenation.

The consumer-side concerns that sit on top of this contract -- deriving model boundary kwargs for non-SP hybrid models, and what a regrouping does to gradients -- are documented by the caller. DSS covers both in its own `docs/packing.md`.
