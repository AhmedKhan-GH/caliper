# Pieces

An agent that uses only Caliper MCP (`caliper-mcp`) can write the graphics of an instrument. The unit of this work is the piece. A piece is a folder with a manifest and WGSL files, and it has two halves. The derive half runs compute passes in the training script and publishes named, typed resources. The draw half runs in the viewer every frame, reads those resources, and draws into a scene panel. A program of the open blueprint is an instance of a piece. It binds the inputs of the piece, sets its parameters, and names its panel.

The sandbox checks both halves before anything runs. Every access of a piece to a buffer stays bounds-checked. A piece never writes a model tensor, and it never adds a message per training step. [GPU Programs](gpu-programs.md) describes the one-pass programs, the sandbox and the shared cadence that the derive half uses. [Piece Format Reference](../reference/piece-format.md) lists the generated manifest schema, resource limits, and check codes.

A piece can add `ui.luau` for interactive panels over Dear ImGui, ImPlot, and a 2-D vector surface through `canvas` ([UI Pieces](../development/ui-pieces.md)). Scripts in `ui.luau` draw paths, Bezier curves, nested transforms, and hit-tested shapes inside `canvas.begin`, and they submit custom model inputs through `cmd.run("run.eval", ...)`. A panel that needs only class scores sends `reply = "scores"` and reads the one source `live:eval.reply` ([Scores Reply](../development/ui-pieces.md#scores-reply)). Two such panels of one instrument send two keys and read `live:eval.reply.<key>`, so that neither panel replaces the request of the other ([Requests by Key](../development/ui-pieces.md#requests-by-key)).

## Piece Folder

A piece is a folder with the manifest `piece.toml`, up to three WGSL files, and an optional `ui.luau` script. The file `common.wgsl` holds structs, constants and functions that both halves include. The file `derive.wgsl` holds the entry points of the derive half, and `draw.wgsl` holds the entry points of the draw half. The file `ui.luau` holds the optional UI script of the piece. The optional folder `sample/` holds one file `sample/<input>.bin` for each input that the manifest names in `sample`. Caliper App reads no other file name.

A workspace piece lives in `<workspace>/pieces/<name>/<version>/`. A name matches `[a-z][a-z0-9_]{0,31}`, and a version is a whole number from 1 to 1,000,000. Thus no path that Caliper App builds can leave the folder `pieces/`. The app refuses a link anywhere in a piece folder, and it opens a file only when its real path lies inside `pieces/`. Each WGSL file holds at most 64 KiB. The samples of one piece hold at most 1 MiB together. A breach gives `piece.bad_path`.

An inline piece lives in one blueprint, in the top-level array `piece`. It has the keys of `piece.toml`, and its table `files` holds the WGSL under the keys `common`, `derive` and `draw`. A blueprint holds an inline piece for a quick experiment, and `piece.save` moves it into the workspace.

## Piece Manifest

The manifest names the piece, its inputs, its parameters, its resources, its imports and the passes of each half. The files of a piece declare no `@group` and no `@binding`. Caliper writes every binding from the manifest, as the section Generated Header shows.

| Key | Value |
|---|---|
| `name` | The name of the piece, at most 32 characters |
| `version` | The version, 1 when absent. A saved version never changes. |
| `description` | One line that says what the piece draws or publishes, at most 256 characters |
| `inputs` | At most 8 typed inputs that a program binds |
| `params` | At most 16 typed parameters with defaults and ranges |
| `resources` | At most 8 resources that the derive half writes |
| `imports` | At most 8 shader modules by name and version, such as `colormap@1` |
| `depends` | At most 8 pieces, by `name` and `version`, whose outputs feed the buffer inputs of this piece |
| `derive` | The passes and limits of the derive half. It is absent for a piece that only draws. |
| `draw` | The camera, buffers, targets, passes, item map, text table and limits of the draw half. It is absent for a piece that only publishes. |
| `ui` | The frame limit and metadata of `ui.luau`. It is absent for a piece without a UI script. |
| `sample` | A small input for each named input, as `input` and `shape` |
| `hash` | `sha256:` and 64 lowercase hex digits. Caliper computes it, and a given value must match. |

### Inputs and Parameters

An input of kind `tensor` binds a tensor of the training script. The derive half reads it read-only and in place. An input of kind `buffer` binds a published buffer resource of another program, and the draw half reads it.

| Input Key | Value |
|---|---|
| `name` | The WGSL name of the generated array |
| `kind` | `tensor` or `buffer` |
| `dtype` | For a tensor, `f32` (default), `i32`, `u32`, `u8` or `u16`, or two to five of them joined by `\|`, such as `f32\|u8`. The bound tensor must have one of these types. |
| `rank_min`, `rank_max` | For a tensor, the fewest and the most axes, 1 and 8 when absent |
| `element`, or `struct` with `fields` | For a buffer, the layout that the bound resource must have |
| `title` | The label of the input in the builder |
| `optional` | `true` when a program may leave the input unbound. `false` when absent. |

A tensor input of one 32-bit type binds an array of that type. A tensor input whose dtype names `u8` or `u16`, or several types, is typed by its binding. The header binds the bytes of its tensor in place as `array<u32>` under the name of the input, and it declares two names more. The constant `<name>_type` holds the bound type as `CALIPER_F32`, `CALIPER_I32`, `CALIPER_U32`, `CALIPER_U8` or `CALIPER_U16`. The accessor `<name>_at(i: u32)` returns element `i` of the tensor. It returns `f32` when the dtype names `f32`, else `i32` when it names `i32`, else `u32`. The accessor returns zero at or past the element count of the tensor, which the field `<name>__len` of `shapes` holds. The script composes the header for the bound type, thus the same piece reads a u8 image or an f32 image without a copy. A rebind to a tensor of another type is refused, because the program must compile again. The raw words stay readable within the binding, which holds the bytes of the tensor rounded up to a whole word.

A program may leave an optional input unbound, and the piece then sees a declared default instead of a tensor that it does not need. An unbound tensor input has the shape (0, 0, 0, 0) in `shapes`, and every read of its array gives zero. An unbound buffer input has the count 0 in `counts`, and a pass whose `instances` names it is skipped. A bound tensor never has an axis of 0, because the script imports no tensor without elements. Thus `shapes.<name>.w == 0u` tells a piece that the input is unbound.

A parameter is a field of the generated struct `Params`, and both halves read it as `params.<name>`. A parameter without a value in the program gets a range control from `min` to `max`. Without a range it keeps its default.

| Parameter Key | Value |
|---|---|
| `name` | The name of the field |
| `type` | `f32` (default), `i32` or `u32` |
| `default` | The value when the program gives none, 0 when absent |
| `min`, `max` | The range of the control |
| `title` | The label of the control |

### Resources

A resource is a named, typed array that the derive half writes and the viewer reads. A `buffer` holds `count` elements of one plain type or of a struct. A buffer of the narrow element `u8` or `u16` packs four or two elements into each 32-bit word, from the low bits up, and both halves bind it as `array<u32>`. The draw half reads it through the accessor `<id>_at(i: u32)`, which returns zero at or past the valid count in `counts`. A narrow buffer holds at most 134,217,728 `u8` or 67,108,864 `u16` elements, which is 33,554,432 words.

A `texture` has a format and a size for each version. The native derive half writes its texels as a packed `array<u32>` in row order, and it sets the size of the version in `<id>_size`, a `vec2<u32>`. The runtime sets `<id>_size` to the largest sides before each run, thus a piece that never writes it publishes the largest size. A size outside the largest sides, or with more texels than `texels`, gives a version without texels. The viewer checks the format and the size of each version against the manifest, and it makes a texture of that size, which the draw half samples. An `rgba8unorm` or `r8unorm` texture is a `texture_2d<f32>` that the samplers filter.

An `r32uint` texture is a `texture_2d<u32>` that the draw half reads with `textureLoad`. Its optional `fields` declares one pick field, such as `depth: f32` or `class_id: u32`. The field type is `f32`, `i32`, or `u32`. It controls pick decoding and leaves the raw texture bits unchanged. Without a field declaration, the pick field is `value: u32`.

| Resource Key | Value |
|---|---|
| `id` | A WGSL name, unique among the inputs, resources and draw buffers of the piece |
| `kind` | `buffer` or `texture` |
| `element`, or `struct` with `fields` | For a buffer, one plain type or the narrow `u8` or `u16`, or a struct whose fields are written `name: type` in order |
| `count` | For a buffer, the elements, at most 33,554,432 words |
| `counted` | For a buffer, the derive half also gets the counter `<id>_count`. The valid elements are the first min(counter, count). |
| `format` | For a texture, `rgba8unorm` (default, one word a texel), `r8unorm` (four texels a word) or `r32uint` (one word a texel) |
| `width`, `height` | For a texture, the largest sides of a version in pixels, at most 8,192 each |
| `texels` | For a texture, the most texels of a version, `width` times `height` when absent |
| `publish` | `false` for a private resource that never leaves the script. `true` when absent. |
| `clear` | `true` zeroes the resource before each run. `false` when absent, and the contents stay from the run before. |
| `keep` | The versions that the step history keeps, from 1 to 4,096. 256 when absent. |

A field type is `f32`, `i32`, `u32`, `vec2<f32>`, `vec4<f32>`, `vec2<u32>` or `vec4<u32>`. The composer follows the WGSL storage rules. An element holds at most 256 bytes, and a struct has at most 16 fields.

A published buffer holds at most 128 MiB because each viewer binds it whole. This limit matches the default WebGPU storage limit. A published texture holds at most 256 MiB, enough for 8,192 by 8,192 RGBA8 or R32 texels.

The published resources of a piece hold at most 512 MiB together under the protocol cap. The total step-history budget is 2 percent of physical RAM with a 768 MiB floor, and `CALIPER_HISTORY_BUDGET` overrides it. The history reserves up to 512 MiB of that budget for published resources. At the 768 MiB floor, sources share at least the other 256 MiB, and one source keeps at most 128 MiB.

The `lines@1` piece holds 4,194,304 segments in separate 32-byte endpoint rows and 8-byte pick rows. The `mesh@1` piece holds 4,194,304 vertices in separate 32-byte vertex rows and 12-byte attribute rows. Its 4,194,304 triangles, 256 MiB texture, and flag word bring the resource maximum to 480 MiB plus 4 bytes. The split retains scalar values, colors, normals, UVs, and pick indices.

A texture with `texels` 67,108,864 holds versions of up to 8,192 pixels per side and 256 MiB. An `r8unorm` texture of 8,192 by 8,192 pixels holds 64 MiB. A private resource holds at most 64 MiB.

## Piece Halves

The two halves share one manifest and the file `common.wgsl`. They run in different processes and at different times.

### Derive Half

The derive half runs at a pass of the shared cadence, inside the budget of the run. The table `derive` holds `passes` (1 to 8), `time_ms` (no default, at most 50), `memory_mb` (64 by default, at most 512) and `every` (1 to 10,000). A stated `time_ms` is the wish of the piece for the GPU time of one run of its passes. When its runs take longer, the derive half runs at a lower rate with the warning `program.slow_pass` and continues to run, as [GPU Programs](gpu-programs.md) describes. A pass has `entry`, a compute entry point of `derive.wgsl` that is never named `main`, `workgroups` (`[1, 1, 1]` when absent) and `writes`, the resources that the pass changes.

The passes run in their order in one submit, with a barrier between two passes. After a run, the runtime publishes each published resource that a pass names in `writes`. A published resource that no pass names is static, and the runtime publishes it after the first run only. A resource keeps its contents from one run to the next, thus the derive half can keep state such as a running mean. A counter returns to zero before each run.

The derive half reads tensors read-only and without a copy. A pass that writes a tensor input is refused. The budget of the shared cadence and any stated `time_ms` apply to one run of all passes. The producer waits until the GPU ends the pass, thus a long pass holds its training step. A hung device stalls the training's own GPU work in the same way, because PyTorch blocks on that work too. A producer that does not block the training thread is a post-beta follow-up.

Each derive pass is a program of its entry point alone. It binds only the tensor inputs, resources and counters that its entry point uses, and one pass binds at most 8 storage buffers, the default of WebGPU. A piece can thus hold more storage buffers than one pass, such as a mesh with a texture, when it gives the work to several passes. A pass over 8 gives `program.over_web_limits`, which names the pass.

No compute pass of either half may use `var<workgroup>`. The Metal hosts give a compute pass no threadgroup memory, thus such a variable would read zero in Caliper App and hold its values in Caliper Web. `piece.check`, the script, and the app refuse a pass whose entry point uses workgroup memory with `program.workgroup_memory`. A piece keeps partial results in a private resource or a draw buffer instead.

### Draw Half

The draw half runs in the viewer every frame, after the draws of the scene. The table `draw` holds the camera, `buffers`, `targets`, `passes`, `pick`, `text`, `frame_ms` and `memory_mb`.

| Draw Key | Value |
|---|---|
| `camera` | `orbit` (default), `pan_zoom` or `none` |
| `buffers` | At most 4 buffers that the draw half keeps between frames, each with `id`, a layout, `count` and `reset` |
| `targets` | At most 4 offscreen targets, each with `id`, `scale` (1, 0.5 or 0.25) and `clear` |
| `passes` | 1 to 16 passes of one frame, in order |
| `pick` | The item map, with `resource` and `fields` |
| `text` | The text table, with `anchors`, `position`, `string`, `priority`, `strings` or `strings_from`, and `align` |
| `frame_ms` | The most GPU time of one frame in milliseconds, at most 16. Without it, the draw half warns when the median GPU time of its last three frames is longer than the measured interval between the frames of its panel |
| `memory_mb` | The budget of the resources, buffer inputs, draw buffers and targets in the viewer, 64 when absent and at most 512 |

A pass has these keys. A compute pass uses `entry`, `workgroups` and `writes`. A render pass uses the other keys.

| Pass Key | Value |
|---|---|
| `kind` | `compute` or `render` |
| `entry`, `workgroups`, `writes` | The compute entry point, its workgroup counts and the draw buffers that it changes |
| `vertex` | The vertex entry point. Without it, the pass draws the full-screen triangle `caliper_fullscreen` with 3 vertices. |
| `fragment` | The fragment entry point |
| `target` | `host` (default), the color, ID and depth of the panel, or the id of an offscreen target |
| `reads` | The offscreen targets that the pass samples |
| `instances` | A count, a published resource, or a buffer input. Resources use their valid element count, or their texel count for textures. 1 when absent. |
| `vertices` | The vertices of one instance, at most 65,536. It is necessary with `vertex` and without `indices`. |
| `indices` | A published buffer resource or buffer input of `u32` elements. The pass draws its valid elements as an index buffer, and each instance draws all of them. |
| `topology` | `triangle_list` (default), `triangle_strip`, `line_list`, `line_strip` or `point_list` |
| `blend` | `opaque`, `alpha` or `additive`. The default is opaque into `host` and additive into a target. |
| `depth` | `none`, `test` or `write`. The default is `write` with a vertex entry and `none` for a full-screen triangle. |
| `pick` | The fragment returns `CaliperPicked` and writes the item ID at location 1. Only a pass into `host` may do this. |

The passes of one frame run in their declared order. A pass whose `instances` names a resource with no version yet, or with a valid count of zero, is skipped. An offscreen target is `rgba8unorm` at `scale` of the panel size, and it clears to `clear` at the start of each frame. A pass samples a target that an earlier pass of the frame wrote, and never its own target. No pass reads the `host` target. The ID never blends.

A draw buffer keeps its contents from frame to frame, thus motion comes from the draw half. `caliper_view.frame.x` counts the frames since the last reset, and `caliper_view.frame.y` is 1 on the first frame after a reset. The draw runtime zeroes every draw buffer at an install, at a new attachment, and at a new epoch. A buffer with `reset = "cursor"` also returns to zero when the cursor moves by a command, a key or the transport. A buffer with `reset = "resource"` also returns to zero when a resource of the frame changes its version. A change of a parameter never resets a buffer.

An indexed pass has a vertex entry and the topology `triangle_list`, `line_list`, or `point_list`, because a strip would read the index 4,294,967,295 as a restart. Each index becomes the `vertex_index` of the vertex entry. The render graph binds no vertex buffer, thus an index is only a number that the vertex entry reads, and every read of a buffer stays bounds-checked. An index past the valid elements of a resource thus reads zero or an element of the binding, and never memory outside it. The draw runtime checks no index on the CPU, which costs nothing per index. It only holds the index count to the elements of the version, which the buffer holds. A pass whose index resource has no version, or no valid element, is skipped.

The render graph has no custom blend factors, no culling, no storage texture, no multisampling, and no indirect draw or dispatch. A compute pass of the draw half never changes an instance count, because the count comes from the CPU copy of a resource.

## Draw Prelude

The draw runtime puts one fixed WGSL text, the draw prelude, before every pass of a draw half. It is the same in Caliper App and in Caliper Web. It declares these names, which all start with `caliper_` or `Caliper`.

| Name | Meaning |
|---|---|
| `caliper_view` | The uniform `CaliperView` of the frame: the matrices `clip_from_world`, `world_from_clip` and `view_from_world`, the eye, the viewport, the pointer, the time, the step cursor and the frame counters |
| `caliper_selection` | A read-only array of at most 256 entries of the linked selection. Each entry holds the pick ID of a program, the item and the first four integer fields of its item map as tensor indices. |
| `caliper_linear`, `caliper_nearest` | Two samplers |
| `caliper_colormaps` | The Caliper colormaps as one texture |
| `CaliperFullscreen`, `CaliperPicked` | The input of a full-screen fragment and the output of a pass with `pick` |

Inside `caliper_view`, `step` holds the step of the cursor, the newest step, the step of the resources that the frame shows and 1 when the cursor is live. `time` holds the seconds since the install, the seconds since the previous frame and the pixel ratio. `pointer` holds the pointer position in pixels, its buttons and 1 when the pointer is over the panel. A piece reads no state variable by name, thus a piece stays independent of the blueprint that uses it. A parameter carries any value that comes from a state.

### Generated Header

The composer writes the header of each module from the manifest in a fixed order. Thus the app, the script, and Caliper Web bind the same names at the same places. A file that declares `@group` or `@binding` gives `program.binding_not_allowed`.

| Half | Group | Bindings |
|---|---|---|
| Derive | 0 | 0 `caliper: CaliperFrame`, 1 `params: Params`, 2 `shapes: CaliperShapes` |
| Derive | 1 | One `var<storage, read>` array for each tensor input, at the index of the input |
| Derive | 2 | Each resource at 2 times its index, `read_write`, and its counter `<id>_count: atomic<u32>` or a texture's size `<id>_size: vec2<u32>` at 2 times its index plus 1 |
| Draw | 0 | The five bindings of the prelude, then 5 `params: Params` |
| Draw | 1 | 0 `counts: CaliperCounts`, then each published resource and each buffer input, read-only, from 1 in the order of the manifest |
| Draw | 2 | Each draw buffer at its index, and each offscreen target that the pass reads at 4 plus its index |

`CaliperShapes` holds one `vec4<u32>` for each tensor input, named as the input. It holds the last four axes of the shape, padded with 1 at the front. After them, it holds the element count `<name>__len: u32` of each typed input. `CaliperCounts` holds one `u32` for each published resource and buffer input, which is its valid count in the version of the frame: the elements of a buffer, also of a narrow one, and the texels of a texture. `Params` holds the parameters in the order of the manifest. The composer also writes the struct of each layout in both halves.

A piece may not name a resource, input or draw buffer `params`, `counts`, `shapes` or `caliper`, and it may not declare a name that starts with `caliper_` or `Caliper`. A name with a double underscore is also reserved. A breach gives `program.reserved_name`.

## Shader Imports

A shader module is a WGSL file of helpers that pieces import by name and version. The built-in modules live in `src/builder/programs/library/lib/<name>/<version>.wgsl`. A released version never changes, and a change makes the next version. A module may use the bindings of the prelude, and it declares no binding of its own.

| Module | Items |
|---|---|
| `colormap@1` | `sample(map, t)`, `viridis(t)`, `magma(t)` and the rows `VIRIDIS`, `MAGMA`, `RDBU` and `GREYS` of the Caliper colormaps |
| `pick@1` | `id(item)`, the ID of a pick pass, and `selected(item)` and `selected_index(index)` for the linked selection |
| `camera@1` | `clip(world)`, `pixel_direction(a, b)` and `offset_pixels(clip, pixels)` |
| `easing@1` | `smooth(t)` and `out_cubic(t)` |

A piece lists a module in `imports` and calls its items as `<module>::<item>`, for example `colormap::magma(t)`. Caliper resolves the imports before the compiler runs. It checks that each `<module>::<item>` names an imported module and one of its items, and else it gives `piece.unknown_import`. It then rewrites each `::` to `__` and puts the text of the modules, in the order of `imports`, before `common.wgsl`.

The rewrite keeps the length of every line. Thus every line and column of the author files stay where they were. The composed module records its segments, which are the prelude, the generated header, each module, `common.wgsl` and the file of the half. A message of the compiler on a line of the composed text maps back to its file and its line, with the same column. The messages of `piece.check` and the status name that file.

The derive half has no prelude. A module that reads the prelude, which are `colormap@1`, `pick@1` and `camera@1`, stays out of the derive half. A call of one of them from `common.wgsl` or `derive.wgsl` gives `piece.unknown_import`.

## Hashes and Pins

The hash identifies what runs. It is the SHA-256 of these bytes, in lowercase hex after `sha256:`:

1. The line `caliper-piece/1`.
2. The manifest as RFC 8785 canonical JSON, without `hash` and without the files.
3. For each imported module in the order of `imports`, and then for each of `common.wgsl`, `derive.wgsl` and `draw.wgsl` that the piece has, a line `--- <part> <bytes>` and the text with LF line ends.

The hash covers the text of the imported modules, because they run. It does not cover the samples. The canonical JSON and the LF line ends make the hash the same on every platform and in every language that computes it. The editor, the app, and Caliper Web compute it.

A program pins its piece by name, version, hash, and source. The pin is `piece = { name = "...", version = 1, hash = "sha256:...", from = "workspace" }`. `program.create` and `program.patch` write the hash when the pin has none. A pin without a hash in a blueprint file, written by hand or with `blueprint.set_text`, refuses its program with `blueprint.missing_key`, and `program.patch` with the same pin writes the hash. A program keeps its pin until an edit selects another version. Each saved version stays immutable.

When the source of a pin lacks the piece, the state of the program is `refused` with `piece.missing`. When the piece has another hash than the pin, the state is `refused` with `piece.hash_mismatch`. In both cases the blueprint still opens, and the app never pins another version on its own. The person or the agent restores the folder, or pins an existing version with `program.patch`. The app computes the hash from the files that it sends, and it sends a program to the script only when that hash equals the pin. The script checks only the form of the pin hash, because the derive half arrives with imports resolved and without the manifest. Caliper Web computes the hash again from the sections that it receives, and a hash mismatch refuses the program.

### Foreign Blueprints

A blueprint from outside the workspace carries a `provenance` table with `foreign = true`. A program of a foreign blueprint runs only when `provenance.reviewed` holds the hash of its source. For an instance of a piece, the target is `program:<id>` and the hash is the 64 lowercase hex digits of the piece hash. Until a person reviews that hash, the program stays in the `review` state and does not execute its derive, draw, or UI script. The `draw` object of `program.status` also reports `review`.

In Caliper App, a foreign piece in the `review` state displays a Foreign Piece Review Card inside its panel. The card lists the blueprint origin, the piece pin and hash, the active resource limits, and a source preview. When a person clicks the `Approve piece` button, Caliper App writes the target and hash into `provenance.reviewed` as an undoable edit. That approval covers only the exact reviewed hash, and `history.undo` reverts the piece to the `review` state.

No agent, MCP tool, or API caller can approve a foreign piece. Any agent or MCP call to `provenance.approve` fails with `command.not_allowed`. In Caliper Web, `panel.data` withholds the piece source while the piece stays in `review`, and the page shows a read-only review notice. A blueprint from the person's own workspace has no `provenance` table, and its pieces run at once.

## Piece Sources

A program names the source of its piece with `from`.

- `library` is the default. It is the read-only built-in library under `src/builder/programs/library/`. It holds four shader modules (`camera@1`, `colormap@1`, `easing@1`, `pick@1`) and 15 library pieces in `src/builder/programs/library/pieces/<name>/<version>/`: 11 scene pieces (`arrows@1`, `boxes@1`, `depth@1`, `frustum@1`, `image@1`, `lines@1`, `mesh@1`, `path@1`, `points@1`, `segmentation@1`, `surface@1`) and four interpretability pieces (`attribution_graph@1`, `heat_grid@1`, `logit_bars@1`, `token_strip@1`). See [Piece Format Reference](../reference/piece-format.md) for the generated schema and limits.
- `workspace` is the folder `<workspace>/pieces/`, which the piece commands write.
- `inline` is the array `piece` of the open blueprint.

The piece `points@1` draws a cloud of round or square points of a size in pixels, or with `radius_mode` 1 of a radius in scene units. It colors them by one color, by a value through a colormap, or by a packed RGBA value. Its derive half reads a tensor of positions with rank 2, a tensor of values and an optional tensor of radii with rank 1, one radius for each point or one for all. The values are an `f32` value or packed RGBA bits for each point, a `u32` packed RGBA, a `u8` color row of 3 or 4 channels, or an `i32`, `u16` or `u8` class id, which takes the class color of the scene, entry k mod 16. Color mode 2 draws the rows, the packed values and the class colors. A radius becomes `radius * radius_scale * (proj_x, proj_y)` in clip units, with a minimum of half a pixel. The param `radius_scale` is the scale of the model-view, and `proj_x` and `proj_y` are the scales of the projection. Saved renderer images and original pick identities check its pixels and picks within the scene test tolerances.

The params `att_ref`, `fade_w0` and `fade_w1` of `points@1` give the depth cues of the live points view, and at 0 they are off. With `att_ref` above 0, a point is its size times clamp(`att_ref` / w, 0.5, 2) wide, where w is its clip-space w. Past `fade_w0`, its color falls linearly toward half at `fade_w1`, and its hue and alpha stay.

The piece `surface@1` draws a height field as a lit surface in a data box.
Its derive half pools a rank-2 tensor into at most `max_cells` cells, as the `surface` operator does.
Its draw half renders this grid, with saved reference images and original pick identities as test expectations.
The params `x_lo` to `z_hi`, `box_x` to `box_z`, `vmin` and `vmax` set the data box and value range.
Each bit of `fit` takes one of these ranges from the data.

The piece `lines@1` reads positions, values, and a topology tensor. It draws segments, strips with their lengths, or edges from index pairs. The piece `arrows@1` reads origins, vectors, and values. Both pieces support one color, colormaps, packed RGBA, width, depth offset, and translucent colors. The piece `path@1` keeps every s-th row of a tensor at the chosen columns and draws a strip through those rows. Each pick returns the original item index.

The pieces `image@1`, `depth@1` and `segmentation@1` draw color images, depth maps and class masks. Their inputs use `u8` or `f32` for images, `u16` or `f32` for depth, and `i32`, `u16` or `u8` for class IDs. Each piece supports up to 8,192 by 8,192 pixels in a texture of at most 256 MiB. The color texture uses `rgba8unorm` with bilinear sampling. Depth and class textures use `r32uint` with exact texel reads. Depth texels contain float bits, and the image map applies its colormap and optional cloud.

Each image lies flat at a pose or on a camera image plane. Without the optional `pose` input, the piece uses the identity pose. The optional segmentation colors cover class IDs from 0 through 65,535. Classes without a color use the default palette. A pick returns the pixel index and its color, depth or class ID.

The piece `boxes@1` draws up to 1,048,576 boxes with optional rotations, colors, labels, and translucent faces. It supports `u8` and `f32` colors, plus `i32`, `u16`, and `u8` class IDs. Its labels contain UTF-8 bytes in 16 `u32` words per row. The piece selects at most 4,096 labels at box centers through its published `names` resource.

The piece `mesh@1` draws up to 4,194,304 vertices and 4,194,304 triangles. It supports normals, flat faces, one color, RGBA, and scalar values through a colormap. Its `faces` resource holds triangle indices. Without indices, each group of three vertices forms a triangle. Without colors, the one color applies. Optional UVs and a texture add bilinear texture samples, multiplied by vertex RGB with texel alpha. The texture supports up to 8,192 pixels per side and 67,108,864 texels.

The piece `frustum@1` draws the frustum of a pinhole camera.
Its derive half reads a pose tensor and a pinhole tensor with seven numbers.
These are fx, fy, cx, cy, image width, image height and image-plane distance.
It draws four edges from the camera center to the image corners and draws the image outline.
The params set one color and a width in pixels.
Each edge returns the camera's pick, element 0.

Four library pieces draw interpretability views over named tensors published by `caliper.interp`:

| Piece | Purpose |
|---|---|
| `attribution_graph@1` | Draws a graph of signed direct effects with deterministic feature positions and node picks. |
| `token_strip@1` | Draws eight rows of 25 tokens with activation colors, example picks, and two pages. |
| `logit_bars@1` | Draws ten output probabilities with baseline ghost bars and token picks. |
| `heat_grid@1` | Draws a grid of normalized recovery values with layer and token position picks. |

The scene view draws scene parts and blueprint entities with library pieces.
Current senders supply resources in the [Piece Form](../reference/wire-protocol-3-2.md#piece-form).
A read-only decoder preserves per-shape parts in saved recordings.
The view binds entity poses, depth offsets, class colors, camera intrinsics and panel data boxes to the pieces.
A surface entity uses `surface@1`, and a lines entity with a `path` source step uses `path@1`.

A pinhole view draws pieces within the image rectangle and preserves the letterbox.
Selection highlights use pieces too.
`image@1` dims the picture, and extra `points@1` or `boxes@1` instances draw selected rows without depth.
The view reports unsupported parts and piece errors through its notes.

The live points view uses `points@1` in the app and Caliper Web.
Each instance holds at most 4,194,304 points, with selection instances after the base points.
The view supplies positions, packed colors, camera matrices, point sizes, and depth-cue params.
Private GPU payloads pass through textures and asynchronous readback before the view draws them.
Hover, picks, and selections use CPU-visible positions with the same camera.
The view's own points have no agent draw budget.
The Canvas 2D points view of Caliper JS stays available without WebGPU.

A workspace piece with the name of a library piece replaces it only in a program that says `from = "workspace"`. `caliper-mcp` serves each file of the library as a read-only resource under `caliper://library/`. Thus an agent can read a piece before it pins, copies or imitates it.

## Program Instances

A program of a blueprint is an instance of a piece. It holds no WGSL, and none of the one-pass keys `wgsl`, `entry`, `inputs`, `output`, `limits` and `workgroups`. A mix of the two forms gives `program.form_mixed`.

| Key | Value |
|---|---|
| `id` | The id of the program |
| `title` | An optional label |
| `piece` | The pin, with `name`, `version`, `hash` and `from` |
| `bind` | One entry for each input: `live:<tensor>` for a tensor input, and `program:<id>/<resource>` for a buffer input |
| `params` | A number, or a binding reference to a control, a selection or a state, for each parameter |
| `panel` | The `scene` or `ui` panel that the piece targets. Necessary when the piece declares `[draw]` or `[ui]`. |

The editor checks each binding against the catalog. It checks the dtype and rank of a tensor, and the layout of the published resource of another program. An input that is unbound and not optional, or an input bound to another dtype, rank or layout, gives `piece.bad_binding`. Buffer inputs that form a cycle give `piece.cycle`. A binding that names a resource that the other piece does not publish also gives `piece.bad_binding`.

A buffer input makes the programs of a blueprint a graph. Only the draw half reads a buffer input. The viewer gives it the version of the other resource at the cursor.

This example is the piece `confusion_grid` of `tests/programmable_graphics/pieces/`. It draws a 10x10 row-normalized MNIST confusion matrix with one cell for each true and predicted digit pair. Its derive half computes the matrix from live probe logits and labels. It also places one label anchor for each true-digit row along the left margin. Its draw half has one full-screen pass, and its text table holds the ten row labels.

```toml
name = "confusion_grid"
version = 1
description = "Row-normalized 10x10 MNIST confusion matrix with selected-digit highlight and row labels"
imports = ["colormap@1"]

[[inputs]]
name = "logits"
kind = "tensor"
dtype = "f32"
rank_min = 2
rank_max = 2
title = "Probe Logits (N, 10)"

[[inputs]]
name = "targets"
kind = "tensor"
dtype = "i32"
rank_min = 1
rank_max = 1
title = "Probe Labels (N)"

[[params]]
name = "digit"
type = "i32"
default = 0
min = 0
max = 9
title = "Selected Digit"

[[params]]
name = "picked"
type = "i32"
default = 0
min = 0
max = 9
title = "Picked Digit"

[[params]]
name = "gain"
type = "f32"
default = 1.0
min = 0.1
max = 4.0
title = "Gain"

[[resources]]
id = "matrix"
kind = "buffer"
element = "f32"
count = 100

[[resources]]
id = "labels"
kind = "buffer"
struct = "Label"
fields = ["position: vec4<f32>", "string: u32"]
count = 10

[[derive.passes]]
entry = "compute_confusion"
workgroups = [10, 1, 1]
writes = ["matrix"]

[[derive.passes]]
entry = "place_labels"
workgroups = [1, 1, 1]
writes = ["labels"]

[draw]
camera = "none"

[draw.text]
anchors = "labels"
strings = ["True 0", "True 1", "True 2", "True 3", "True 4", "True 5", "True 6", "True 7", "True 8", "True 9"]

[[draw.passes]]
kind = "render"
fragment = "grid"
```

A program then places the piece in the panel `matrix`, and it follows the digit that a pick selects through a state variable and selection reference.

```toml
[[program]]
id = "confusion_view"
piece = { name = "confusion_grid", version = 1, from = "workspace", hash = "sha256:..." }
panel = "matrix"
bind = { logits = "live:probe.logits", targets = "live:probe.labels" }
params = { digit = { state = "digit" }, picked = { selection = "digits", field = "digit", default = 0 }, gain = 1.0 }
```

## UI Pieces and Live Interaction

### UI Piece Panels

A piece can add `ui.luau` and a `[ui]` manifest table to draw custom controls, charts, and overlays on a `primitive = "ui"` panel. Use a UI piece when declarative panels and controls cannot express a custom layout, readout, or pointer tool. A `ui` panel accepts at most one `[ui]` program plus up to 16 `[draw]` programs, or one hybrid piece with both halves. `piece.check` runs the strict Luau checker on `ui.luau`, and [UI Pieces](../development/ui-pieces.md) lists every module signature, option key, and record type. [Instrument Design](instrument-design.md) covers visual choices, continuous gestures, linked updates, and the UI lint rules of `piece.check`.

### Continuous Frame Interaction

Controls inside `ui.luau` drive GPU views and step history without review cards or undo entries. Call `state.set(id, value)` to update a blueprint state variable bound to WGSL `params`. In a live panel, the runtime applies the write with the complete frame. Bound views can read the new value on their next eligible draw. See [Continuous Channel](../development/ui-pieces.md#continuous-channel).

Set `history` on `[[source]]` and `keep` on `[[resources]]` to retain step snapshots for cursor scrub. Call `cursor.get()` to read the history bounds. Call `cursor.set(target)` or `cursor.step(delta)` to scrub, and call `cursor.follow()` to resume live mode. Use `cmd.run(name, args?)` for run changes such as `run.pause` or `run.set_param` that require `CommandQueue` and review gates.

### Embedded GPU Views in UI Panels

A `ui.luau` script embeds GPU scene viewports inside a `ui` panel with `scene.begin(id, w, h, opts?)` and `scene.finish()`. Inside the viewport, `scene.points(id, opts)` renders point clouds through `points@1`, and `scene.lines(id, opts)` renders segments or strips through `lines@1`. A `ui` panel also renders `[draw]` programs that target `panel = "<ui_panel_id>"`, filtered by `opts.program` when set. Pass `opts.panel` to borrow a scene panel outside `[layout]`, or pass `opts.live_scene` for a live scene. Both `opts.panel` and `opts.live_scene` require a live Caliper App window and render placeholders in Caliper Web and single-panel `panel.render`. In Caliper Web, embedded `[draw]` shaders use the new cursor after the page accepts the piece frame.

By default, a viewport uses a 2-D `pan_zoom` camera with Cartesian `y_down = false`, and `opts.camera = "orbit"` enables 3-D orbit. Set `opts.interactive = false` during a handle drag, and the camera stays fixed while `SceneInput` still reports pointer motion. `SceneInput.x`, `SceneInput.y`, `scene.world_to_pixels`, `scene.pixels_to_world`, and `scene.draw_*` all use viewport-local logical pixels (`0..w`, `0..h`) above the GPU texture. When a GPU click resolves, `inp.pick` from `scene.finish()` delivers one frame of `PickData` with `entity`, `program`, zero-based `index`, `fields`, and coordinates. While the pointer stays over the viewport, 30 Hz GPU queries update `inp.hover_pick` and clear it to `nil` on miss or exit.

### Script Tensor Bridges and Step Trajectories

When a script holds raw tensors (`live:<name>`), prefer small one-pass `tensor` programs ([GPU Programs](gpu-programs.md)) plus `StepHistory` and `ui.luau` over multi-pass custom shaders. One `[[program]]` with `output = { kind = "tensor", shape = [...] }` publishes `live:program.<id>` into the catalog, and a `[[source]]` with `history` stores step snapshots once. Do not duplicate step history inside custom WGSL ring buffers, and do not pack large projection matrices into the 16 scalar `params` slots.

Keep `sources.tensor(slot)` inputs below `65,536` values (`kTensorValuesMax`). For a multi-item image bank `[N, H, W]`, publish `live:program.<id>` and slice one item in a `[[source]]` with `op = "slice"`, `axis = 0`, and `index = { state = "<id>" }`. When `inp.pick` resolves on click, call `state.set("<id>", inp.pick.index)` to select the image. The next eligible image draw can use the new index, even while the run is paused. To read one item's trajectory across kept training steps without extra GPU memory, chain `op = "window"` (`steps = ...`) before `op = "slice"` (`axis = 1`, `index = { state = "<id>" }`) on the `history` source (`window` must precede reference-bound `slice` steps).

Inside `ui.luau`, maintain any high-dimensional orthonormal projection basis directly in Luau tables. When the user drags an axis handle, offset that axis row in 2-D, place the dragged row first, orthonormalize all rows with Gram-Schmidt, and restore row order. Project the current step into `scene.points` (`points@1`), project the selected item's path into `scene.lines` (`lines@1`), and draw axis handles with `scene.world_to_pixels` and `scene.draw_*` (`interactive = false` during drags). Scrub steps with `cursor.set(target)`, `cursor.step(delta)`, and `cursor.follow()`, then check `panel_data` and `capture_frame` to confirm zero errors.

## Piece Commands

Each command maps to one Caliper MCP tool, with the first dot of its name replaced by `_`. The commands `piece.check`, `piece.list`, `piece.show`, and `program.read` read. The commands `piece.save`, `piece.copy`, `piece.update`, and `piece.remove` change the workspace or the open blueprint.

| Command | Arguments | Function |
|---|---|---|
| `piece.check` | `piece`, `headers` | Checks a piece without saving it. It returns `ok`, the messages with file, line and column, the hash, one item for each pass and the generated header of each half. |
| `piece.list` | `from`, `match` | Lists pieces, their inputs, parameters, outputs, hashes, halves, and program pins. Workspace rows also list saved instrument IDs. |
| `piece.show` | `name`, `version`, `from` | Returns one piece with its manifest, its files, its folder and its pins. The newest version of the first source that has the name is the default. |
| `piece.save` | `name`, `version`, `dry_run` | Moves an inline piece into the workspace and pins its programs to it, in one undo step of the blueprint. |
| `piece.copy` | `name`, `from`, `version`, `as` | Copies a library, workspace, or inline piece to version 1 under an unused workspace name. The default source is the library. |
| `piece.update` | `piece`, `base_version` | Writes a new workspace version. Omit the version in `piece` to use the next version. Supply `base_version` to move matching workspace pins in the open blueprint. |
| `piece.remove` | `name`, `version`, `from` | Removes one workspace version and its folder. |
| `program.read` | `id`, `resource`, `step`, `first`, `count` | Reads elements of a published resource at a step from the step history. |

`piece.check` composes each pass with the prelude and the generated header, and it compiles it as the script and the viewer compile it. The messages of the compiler name the file and the line in that file. `piece.update` and `piece.save` run the same checks first. `piece.update` returns `name`, `version`, `hash`, `path` and `messages`, and `piece.save` also returns the programs that now pin the piece.

Each workspace row in `piece.list` has two usage fields. The `instruments` array lists each saved instrument ID once, in alphabetical order.
If Caliper cannot read an instrument, `piece.list` keeps the readable rows and returns a `usage_warning`.
The `instruments` arrays then contain only the known pins. Remove refuses until Caliper can check all saved instruments.
Undo and Redo also protect the workspace versions they can restore.

The `pinned_by` array lists program IDs in the open blueprint. After a pin edit, save the instrument to update its entry in `instruments`.

For example, open a copy of Class Separation and request `mnist_class_axes` version 3 with `piece.show`.
Edit the returned piece, omit its hash and version, and send it to `piece.update` with `base_version` set to 2.
The command checks the new piece and its program bindings before it writes the version.
All matching programs in the open copy take the new version and hash in one undo step.
Undo restores their previous pins. The new version stays in the workspace.

`piece.remove` is destructive and asks for the card of the person when an agent sends it. A pin in the open blueprint, a saved instrument, or undo history gives `piece.in_use`. The refusal names the saved instruments that pin the version. A library piece gives `piece.read_only`. `piece.save` and `piece.update` on a version that exists give `piece.exists`. A command that names a piece that the source lacks gives `piece.not_found`.

`program.create` takes the keys of Program Instances. With `inline`, it adds a whole piece to the inline pieces of the blueprint in the same undo step. `program.patch` changes `piece`, `bind`, `params`, `panel` and `title`. `program.remove` removes an instance as it removes any program.

`program.read` returns `step`, `count`, `elements` and `kept`. `count` is the number of valid elements of the version at or before `step`, and the cursor step is the default. Each element is the list of the numbers of its fields in order. A vector field gives one number for each component. `count` is at most 1,024 and 16 by default. `kept` holds `versions`, `first` and `last` of the versions that the history holds.

## Program Status and Events

`program.status` gives an instance the kind `piece` and its pin. The derive half reports as for any program, with `host`, `state`, `every`, `memory_bytes` and `error`. An instance that draws also has a `draw` object with `state` (`waiting`, `review`, `compiled`, `running`, `refused` or `stopped`), `frame_ms`, `frame_limit_ms`, `memory_bytes`, `memory_limit_bytes`, `resource_step`, `draws`, `instances`, `error` and `warning`. `draws` is the number of draw records that the last encode call of the draw half gave. `instances` is the sum of their instance counts. Both are 0 when that call drew nothing. Both `error.where` and `warning.where` name the pass, such as `draw.passes[1]`.

The event `program` carries the keys `half` (`derive` or `draw`) and `pass`, the index of the pass or null. An agent waits for the event `compiled` of both halves of an instance before it reads. The changes `warned`, `stopped` and `refused` carry the codes of this page. The event `pick` carries the keys of the next section. [Run Control and Events](run-control-and-events.md) lists all events.

## Resources and Step History

The script sends each version of a published resource to a viewer as one RESOURCE message. The message needs the capability `resources` on both ends. A script that does not announce it refuses an instance with `program.resources_unavailable`. One message carries one resource, thus a small resource never waits for a large one. A version of more than 8 MiB goes as RESOURCE parts of 8 MiB, which the viewer puts together and shows only whole ([Caliper Net 3.2](../reference/wire-protocol-3-2.md#resource-parts)).

The script sends the frames of a pass to a viewer in chunks of at most 8 MiB and 64 KiB, which is half of the 16 MiB control queue of a connection. A chunk goes only when the viewer's queue then holds at most that much. This count also holds the frames that other programs gave to that viewer in the same pass and that the script has not queued yet. The first chunk goes with the pass or not at all, thus a viewer that falls behind skips whole passes and gets a later pass when it catches up. The other chunks of a pass wait for the viewer, and each step sends the chunks that then fit. A viewer takes no other pass until they went, and a pass makes no copy of its resources while every viewer waits. Two programs that publish 8 MiB each do not fit in one pass of a viewer. The program that the viewer skipped goes first at the next pass, thus the programs reach the viewer in turn. The time of the copies and of the chunks counts toward the overhead of the passes, thus the cadence stretches for a piece that publishes large versions. A pass that would send more than 128 MiB of one buffer, 256 MiB of one texture, or 512 MiB together, from a manifest that did not pass the app's check, stops the program with `program.resource_too_large`.

The app keeps the versions of each published resource in the step history under `<program>/<resource>`, beside the kept steps of the sources. A resource keeps at most `keep` versions. When its ring is full, the history drops every second kept version. From then on it keeps a version only when its step lies far enough after the newest one. Thus the kept versions span the whole run evenly, and the step cursor scrubs the whole training. The viewer gives the draw half the newest kept version at or before the cursor. A version that replaces another at the same step, as after a fork from that step, takes its place in the history, in the draw and in picks and labels.

The app keeps only a version that the pinned piece declares. The program must be in the open blueprint, the piece must publish a resource of that name, and the version must have the declared stride, at most the declared count and count times stride bytes. A texture version must have the declared width and height. The app refuses every other version and keeps nothing of it. These limits hold for the resources in the step history:

| Limit | Value |
|---|---|
| Resources of one program | 8, as many as a piece declares |
| Resources of all programs | 128, 8 for each of the 16 programs of a script |
| Bytes of one resource version | 128 MiB for buffers, 256 MiB for textures |
| Bytes of all resources | 512 MiB within the step-history budget (2 percent of physical RAM, 768 MiB floor, or `CALIPER_HISTORY_BUDGET`) |

Over the bytes of all resources, the largest rings drop every second version first. Then the largest rings drop their oldest versions, down to one version each. A version that does not fit beside one version of each other resource is not kept. The history can keep two versions of a texture of 256 MiB alone. Other resources share the same budget. Of a piece that publishes 512 MiB at each pass, it keeps one version of each resource, the newest, and the cursor finds no older pass of that piece.

The blueprint saves the pins, the bindings, the params and the inline pieces, and it never saves a resource. When an instrument opens, the app resolves each pin, checks each piece and sends each program to the attached script. The script publishes again from its next pass. Without an attached run, the state of the program is `waiting`.

## Selection and Picking

A pass with `pick = true` writes `pick::id(item)` at location 1 of the `host` target in every frame. The ID holds the pick ID of the program and the item. The pick ID of a program starts above the IDs of the entities of the scene. The scene view reads a 16 by 16 window around the pointer from the newest completed frame, with its ID and depth. A hit of a built-in entity wins only when its depth is nearer.

The item is the index of an element of the resource that the item map names. The item map lists 1 to 8 fields of that element, and each field is an `f32`, `i32` or `u32` field. The item map of a texture names its one field: `rgba` for an `rgba8unorm` texel or the declared scalar field for an `r32uint` texel, or `value` when absent. Its item is a texel of the version in row order. An `r8unorm` texture and a narrow buffer have no item map. The viewer reads the element from the CPU copy of the version that the frame showed. It then makes a `pick` event with these keys beside the common ones.

| Key | Value |
|---|---|
| `program` | The id of the program |
| `item` | The element index |
| `step` | The step of the version |
| `fields` | The fields of the item map for this element, by name, as numbers |
| `index` | The first four integer fields as tensor indices, and -1 where there are fewer |

A pick in a panel with the option `select` writes a state variable from a field. The field names of a piece are those of its item map. Every draw half of the blueprint also reads the pick through `caliper_selection`. Thus `pick::selected(item)` and `pick::selected_index(index)` let one program mark the head that a pick in another program chose.

`selection.set` makes the same pick without a pointer. With `panel`, `program` and `item`, it picks the element `item` of the item map of that program at the cursor. The program must draw a piece with an item map in that panel. The result is `fields` with the keys of the table above, and the command makes the same event, state writes and linked selection as a click. `clear` removes the selection. The command changes the session and not the blueprint, thus it has no undo step.

| Code | Cause |
|---|---|
| `selection.bad_item` | The program draws no piece in the panel, `item` is not a whole number from 0 to 4,294,967,295, the program has no version at the cursor yet, or `item` lies beyond the valid count |
| `program.not_found` | The open blueprint has no program of that id |
| `program.bad_pick` | The piece has no item map, or the item map names no buffer |

## Program Text

The viewer owns text. A piece publishes the anchors of its labels in a buffer resource, and its text table names them. The table has `anchors`, the resource, and `position`, a `vec4<f32>` field whose xyz is the world position of the label. It has `string`, a `u32` field that indexes `strings`, and an optional `priority`, an `f32` field. The list `strings` holds at most 4,096 strings of at most 64 bytes each.

The strings can also come from the run. With `strings_from`, the table names a published buffer resource or buffer input in place of `strings`, and each of its valid elements is one string. The layout of that buffer holds only `u32`, `vec2<u32>` and `vec4<u32>` fields, at most 64 bytes, and a resource of it holds at most 4,096 elements. The bytes of an element are UTF-8 text, and the first zero byte ends the string before the end of the element. The viewer reads the version of that buffer that the frame shows, and it checks each string again. A string that is not valid UTF-8 leaves its labels out. Thus the strings of a table are at most 4,096, each of at most 64 bytes and 256 KiB together, whichever source they come from. A derive half writes the strings of a run, such as the label of each box, from a tensor of packed bytes.

The key `align` says where the viewer puts each label. With `placed`, the default, the placer chooses one of eight places around the anchor, as for the other labels of the panel. With `left`, `right`, or `center`, the viewer pins each label at its anchor. The start, end, or middle of the text sits on the anchor, and the text centers vertically. A pinned label does not move away from a label that it overlaps, and the labels that the placer places after it keep clear of it. Axis labels use it.

The scene view reads the anchors of the version that the frame shows and projects them with the camera. It places at most 512 labels with the overlap rule and the leader lines of the other labels of the panel. A label of a higher priority wins an overlap. When more than 512 anchors are valid, the anchors of the highest priority stay. A position or a priority that is not a finite number leaves the anchor out. A string index outside the table leaves it out too. The anchors come from a derive half only, because only the derive half output reaches the CPU. A table that breaks its limits gives `program.bad_text`.

### Hover Labels

The optional `text.hover` table maps a local pointer hit to one label.
For example, `hover = { anchor = 33, string_offset = 32 }` uses anchor 33 and string `32 + item`.
The anchor retains its published position, priority, and alignment.
The viewer hides this anchor when the pointer has no current hit in that program.
The anchor's stored string index does not control a hover label.

The `anchor` field is required, and `string_offset` defaults to zero.
The anchor must fit its resource and have an index below 512.
A hover label requires a buffer item map.
The string offset plus the declared item count must fit the string table.
Strings can come from the manifest or a published resource with a declared count.
A buffer input has no declared count and cannot supply hover strings.

The app and Caliper Web use the program ID target for the local hit.
Pointer exit, camera motion, a drag, or a node resource change clears the previous hit.
The text resources and item map must show the same step.
The hover does not write selection state, send a command, or request a derive pass.
All existing string and label limits apply, and a piece without `text.hover` retains its text behavior.

### Selected Labels

The optional `text.selected` table selects one label from the current draw parameter.
For example, `selected = { anchor = 32, param = "selected_node", string_offset = 32 }` uses string `32 + selected_node`.
The app and Caliper Web use the same parameter bytes as the draw frame.
A selection change needs no new derive pass, resource version, or model step.
The anchor retains its published position, priority, and alignment.
Its stored string index does not control the selected label.

The `anchor` and `param` fields are required, and `string_offset` defaults to zero.
The parameter must have type `i32` or `u32` and name an item in the shown buffer item map.
A negative value, an absent item, or an invalid string hides the label.
The anchor, item map, and text resource must show the same step.
The selected anchor must differ from the hover anchor.
The anchor and string limits for hover labels also apply to selected labels.

## Camera

The viewer owns the camera. A piece selects `orbit` for the 3-D orbit camera of the panel, `pan_zoom` for its 2-D camera, or `none`. The camera `none` gives identity matrices, for a piece that draws in clip space. The programs of one panel must agree. The first program of the panel sets the camera. `program.create` and `program.patch` refuse a program that selects another one with `program.camera_conflict`, and `blueprint.validate` names each later program of a blueprint that holds such a panel. The viewer also refuses the later program with the same code. The saved views of the panel and the commands `camera.get`, `camera.set` and `camera.save` work as they do for entities. A panel that holds programs alone frames their box, -1 to 1 on each axis, and opens at its `view_camera`: the angles of an orbit with the fit of the box at those angles, and its target and distance when it gives them.

## Draw Budget and Removal

A draw half writes only the color, ID and depth of its panel and its own targets. The draw runtime records the passes of each program in its own submit after the frame of the scene. The GPU time of that submit is the frame time of the program. Where the backend has no timestamps, the draw runtime measures the time from the submit until the work finishes, which is an upper bound.

A training run on the same GPU can delay a correct frame by a second or more. A frame that is not done 1 s after its submit is late, and the program submits no new frame until it is done. A late frame draws late, and the draw runtime does not discard it. While a program of a view is late, the view keeps its last picture. When the frame is done, the view draws its whole picture again. A view whose target has no picture yet, for example after a resize, draws what it can and draws the late program when its frame is done.

The source of the piece selects the time rules of its draw. The pin names the source with `from`, as [Piece Sources](#piece-sources) describes. A `PROGRAM` frame whose pin has no `from` gets the rules of a workspace piece. A frame over 250 ms of GPU time is heavy, which is more than 15 times the largest `frame_ms`. Each source has these rules:

- A library piece gets no time-based stop of its draw. Heavy frames, late frames in a row and a frame that stays pending do not stop it. It stays `running`, and it is late while a frame is late.
- A workspace piece or an inline piece gets a warning first. When heavy frames in a row pass 1 s of GPU time together, it gets the recoverable warning `program.draw_over_time`, and it stays `running`. Where the backend has no timestamps, three late frames in a row give the same warning. Only a frame that is not done 30 s after its submit stops it with `program.draw_timeout`.
- For every piece, a late frame that the driver ended stops the program with `program.draw_timeout`. This stop is the failure report of the platform, for example `MTLCommandBufferErrorTimeout` on Metal, and not a time rule of Caliper. Apple documents no duration for it.

The 30 s is a hang guard and not a frame budget. It comes from the GPU watchdog of Chromium, the constant `kGpuWatchdogTimeout` in `gpu/ipc/common/gpu_watchdog_timeout.h`. Its base value is 30 s on Windows, 25 s on macOS and 15 s on other platforms. After this time, Chromium treats a GPU thread without progress as hung. The guard uses the largest of these values.

The draw runtime cannot stop a pass that runs on the GPU. A draw that goes over its frame budget records a warning in status and events while it keeps drawing. The warning clears when the frame time returns within the limit. A draw that the driver ended, a hung draw of a workspace or inline piece and a draw that passes its memory budget stop and release their objects. Other programs of the panel keep drawing, and the derive half keeps its own limits.

| Condition | Result |
|---|---|
| A program is over `frame_ms` on 30 frames in a row | `program.draw_over_time` warning, naming the costliest pass |
| A frame is not done 1 s after its submit | The frame is late. The view keeps its last picture, and the program submits no new frame until the late frame is done |
| Heavy frames in a row of a workspace or inline piece took more than 1 s of GPU time together | `program.draw_over_time` warning |
| Three frames in a row of a workspace or inline piece are late, on a backend without timestamps | `program.draw_over_time` warning |
| A frame of a workspace or inline piece is not done after 30 s | `program.draw_timeout`, at once |
| The driver ended a late frame | `program.draw_timeout` |
| The programs of one panel together are over 16.7 ms on 30 frames in a row | `program.draw_over_time` warning for the costliest program |
| A resource, a draw buffer or a target would pass `memory_mb` | `program.draw_over_memory` |
| The graphics layer refuses a submitted frame | `program.layer_refused` |
| A version is larger than its declared resource, or does not match its layout and count | `program.resource_too_large` or `program.bad_resource` |

The `draw` object of the status stays `running` with `warning` set for a frame-budget warning. It shows `stopped` with `error` set for a timeout, refusal or memory breach. Both objects include the code and the `where` of the pass, such as `draw.passes[2]`. For example, a warning message reads "digit_ring: draw pass 2 (bloom) took 50.0 ms a frame, above its 4 ms". A stopped program frees its buffers and targets. A change of the program installs it again.

## Refusals

The editor, the script and the viewer refuse a piece with a stable code before anything runs. The codes of pieces and instances are in this table. The code `program.compile_failed` and the other codes of GPU programs keep their meaning for both halves.

| Code | Cause |
|---|---|
| `piece.bad_name` | A name or a version outside its form |
| `piece.bad_manifest` | A key, a count or a value of the manifest |
| `piece.bad_path` | A file outside its folder, a link, or a file name that a piece cannot have |
| `piece.unknown_import` | No such shader module, or `<module>::<item>` names nothing |
| `piece.not_found` | A command names a piece that its source lacks |
| `piece.missing` | A program pins a piece that its source lacks |
| `piece.hash_mismatch` | A pinned or given hash differs from the hash of the piece |
| `piece.exists` | That name and version exist in the workspace |
| `piece.read_only` | A command would change a library piece |
| `piece.in_use` | The open blueprint, a saved instrument, or undo history needs that workspace version |
| `piece.bad_binding` | An input that is unbound and not optional, or bound to another dtype, rank or layout |
| `piece.cycle` | A piece depends on itself, or a program binds a resource of its own |
| `program.form_mixed` | A program has keys of the one-pass form and a pin |
| `program.bad_resource` | A kind, count or size of a resource, a published buffer above 128 MiB, a texture above 256 MiB, published resources above 512 MiB together, or a duplicate id |
| `program.bad_layout` | A field name or type, or a stride over 256 bytes |
| `program.unknown_resource` | A pass, an item map or a text table names no resource |
| `program.bad_pass` | The kind, entry, target or values of a pass |
| `program.target_cycle` | A pass reads its own target, or a target before a pass writes it |
| `program.bad_pick` | The item map names no field, or the piece has no pass with `pick` |
| `program.bad_text` | The anchors lack their fields, the strings break their limits, both `strings` and `strings_from` are given, or the buffer of `strings_from` has another layout or more than 4,096 elements |
| `program.camera_conflict` | Two programs of a panel select two cameras. The editor, `blueprint.validate` and the viewer give it. |
| `program.binding_not_allowed` | A file declares a binding, or a pass writes a tensor input |
| `program.reserved_name` | A file declares a reserved Caliper name or a name with a double underscore |
| `program.entry_stage` | An entry point of the wrong stage, none, or the name `main` |
| `program.interface_mismatch` | A fragment entry reads a location that the vertex entry does not write, or with another type or interpolation, or a vertex entry reads a vertex attribute |
| `program.over_web_limits` | A pass goes over a default limit of WebGPU, such as a derive pass that binds more than 8 storage buffers |
| `program.workgroup_memory` | An entry point of a compute pass uses `var<workgroup>` |
| `program.resources_unavailable` | The attached script takes no pieces |
| `program.browser_refused` | WebGPU refused a module or pipeline in Caliper Web |

The manifest check holds every pass to the default limits of WebGPU, thus a piece that runs in the app also runs in Caliper Web. One stage binds at most 8 storage buffers. As a result, the published resources, buffer inputs, and draw buffers of a piece number at most 7 beside the selection. The derive half counts the storage buffers of each pass after compilation, because a pass binds only what its entry point uses.

## Caliper Web

Library scene pieces require vertex storage.
On a WebGPU device in compatibility mode without vertex storage, Caliper Web reports `program.browser_refused` for each affected entity.

Caliper Web runs the same draw half from the same WGSL and the same declaration. It receives each draw half as `PROGRAM` from the script and the resources as `RESOURCE`. It checks names, files, imports, and the hash with the same code that the app compiles. A hash that differs from the pin refuses the program. It then gives each composed module to WebGPU. A compilation message or a refused pipeline refuses the program with `program.browser_refused`, and the line maps back to its file.

Caliper JS has no compiler of its own, because WebGPU keeps each draw inside its bindings. The blueprint page reads the instances and newest resources of a scene panel through `panel.data` and draws them with the same WebAssembly module. A program of a foreign blueprint stays in review there until the app reviews it. Caliper JS keeps no step history and draws the newest version of each resource. It keeps a version only of a resource that the piece publishes, with at most the declared count and bytes, and it holds at most 16 programs of a script within a 512 MiB total budget. Without timestamps, the frame time stays unknown, and only 30 frames in a row over 250 ms record a `program.draw_over_time` warning. The rules of late frames apply as in the app. Three late frames in a row give a workspace or inline piece the same warning, and a frame that is not done after 30 s stops it with `program.draw_timeout`.

## Builder Pane

The palette of the builder pane has a group Pieces. It lists one row for each entry of `piece.list`, named `<name>@<version>`, with the source of the piece and its description. The pane refreshes the list when a piece command changes the workspace.

The row menu has Show Source and Fork. A workspace row also permits New Version and Remove.
Show Source displays each file as read-only text. Fork asks for the new workspace name.
New Version accepts source text from the clipboard and moves the matching pins in the open instrument.

A person drags a piece row onto the middle of a scene panel, or focuses a scene panel and uses Add. The pane then sends `program.create` with the pin of the piece and that panel. The pane binds no input. A piece with inputs is refused with `piece.bad_binding`, and the message says that the program must be written in the blueprint text or by the agent. A drop that would make a new panel is refused with `program.bad_target`, because a piece makes no panel. A piece that only publishes needs no panel.

## MNIST Probe Instrument

The MNIST probe instrument verifies the full piece pipeline through `caliper-mcp` alone. An agent starts `python/caliper/examples/mnist.py` (`python -m caliper.examples.mnist`) as a managed run. The script trains the canonical PyTorch MNIST CNN and publishes `live:loss`, `live:accuracy`, `live:probe.images`, `live:probe.labels`, and `live:probe.logits`. The instrument puts two custom graphics in two scene panels with no built-in primitives, a multi-line chart with a legend, a two-tab curve strip, and an intervention toggle.

The workspace pieces live in `tests/programmable_graphics/pieces/`. The piece `digit_ring` computes per-digit probe accuracy, error counts, and confidence in its derive half. Its draw half renders ten 3-D columns on a ring with picks and digit labels. The piece `confusion_grid` computes the 10x10 row-normalized confusion matrix and draws it with a fragment-only pass and row labels. Its parameters follow the `digit` state and the last pick in `digits`.

The agent writes both pieces with `piece_check` and `piece_update`, and places them with `program_create`. After training improves probe accuracy, `cursor_set` scrubs between the first kept step and the live step. A pick with `selection_set` returns the digit fields, updates the `digit` state, and highlights the selected row in `confusion_grid`. An ablation on `fc1` drops probe accuracy, and a clear restores it. The Training Debugger adds run forks. Until then, `run_fork` refuses.

## Limits

These parts are not built, and the pieces do not depend on them.

- Custom blend factors, targets wider than eight bits, indirect draws, storage textures, multisampling and node materials.
- A derive half that reads the output of another derive half.
- Kept versions in Caliper Web, which draws the newest version of each resource.
- Resources as catalog sources, and recordings of resources.
- The derive half on a platform other than Metal.
- A preview of a piece from its sample.

Two points need care when a piece is written. Without multisampling, geometry thinner than one pixel aliases, thus a width of at least one pixel times the pixel ratio keeps it visible. The timestamp query is optional in WebGPU, thus a browser without it does not know the frame time, and it warns on a draw only when frames exceed 250 ms.

## Tests

[Testing](../development/testing.md) lists the tests of pieces. The test `tests/piece_path/driver.py` follows one piece from its command to a pick on MNIST `live:fc1.weight`. The test `tests/draw_parity/` compares Caliper App and Caliper Web on a recorded MNIST instrument (`tests/draw_parity/dashboard/`). The tests `caliper_programmable_graphics_acceptance` and `caliper_dashboard_viewer_acceptance` build and inspect the MNIST probe instrument through `caliper-mcp`. Each refusal of this page has a test in `src/builder/programs/tests/test_pieces.cpp` or in the suite of the runtime that gives it.
