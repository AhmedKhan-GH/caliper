# Caliper Net 3.2

This page specifies the built parts of Caliper Net wire protocol version 3.2. Producers, the hub and viewers build scenes: the capability `scenes`, the live view kind `scene`, the messages SCENE_UPDATE with every part, SCENE_TRANSFORMS, SCENE_CLEAR and SCENE_CLASSES, the VIEWS key `scene` with its starting camera, and the default data view of a scene. The codecs build the whole draft besides: timelines and stamps, the dtype `u16`, text logs, bar charts, split updates and the messages of recordings, which no producer or server sends yet, except the stamps of snapshots and series from `caliper.serve()`, C++ `Session`, and the hub ([Timelines, text logs, bar charts and recordings](#timelines-text-logs-bar-charts-and-recordings)). Everything else follows [Caliper Net](wire-protocol.md), whose frame layout, decode order, terms, and rules apply unchanged.

!!! note "Status"
    A draft. The minor version 2, the capabilities, the kinds 6 to 9, the message types `0x0070` to `0x0074`, `0x0078` to `0x007B` and `0x0080` to `0x0082`, the dtype 6 and the error codes are proposals that the owners of the protocol have not confirmed, so they may still be renumbered. They are one line each in a separate block at the end of `include/caliper/live_net.h` and of each codec. Senders keep writing minor 1 in their frames until 3.2 is confirmed; a peer decides by a capability, never by the minor version. Every 3.1 message keeps its meaning and its encoding.

## Implementation Status

| Piece | Built |
|---|---|
| Capability | `scenes`, `scene_pieces`, `timelines`, `programs`, `interventions`, `resources`, `text_params`, `interpretation`, `finished_runs`, `eval_full_occlude`, and `audio` |
| Kind | `scene` (6), with the VIEWS key `scene` and its `view_camera`, and `audio` (9), with `sample_rate` and frames-first float32 PCM |
| Messages | SCENE_UPDATE with the parts `points`, `lines` (segments, strips and index-pair edges), `arrows`, `boxes`, `mesh`, `image` (color, depth, segmentation and encoded) and `camera`. Also SCENE_TRANSFORMS, SCENE_CLEAR, SCENE_CLASSES, the section `stamp` of each, and `stamps` of SCENE_TRANSFORMS |
| Dtype | `u16` (6) |
| Data view | The default scene data view, resolved |
| Codecs | Python `python/caliper/_wire.py` (`_wire_frame.py`, `_wire_messages.py`, `_wire_dataview.py`, `_wire_controls.py`, `_wire_scenes.py`, `_wire_programs.py`, `_wire_recordings.py`), C++ `src/host/net/wire.h` and `src/host/net/wire.cpp` (`wire_controls.cpp`, `wire_scene.cpp`, `wire_programs.cpp`, `wire_timelines.cpp`), and TypeScript `web/src/protocol/codec.ts` (`frame.ts`, `messages.ts`, `controls.ts`, `param-text.ts`, `scenes.ts`, `programs.ts`, `timelines.ts`), verified against `tests/fixtures/wire_v3/v3_2` |
| Producer | `caliper.scene` in Caliper Py on `caliper.serve()`, for both the Python and native senders ([Scene Calls](../python/scene-calls.md)) |
| Hub | Forwards the scene messages to the viewers that announced `scenes` and keeps a scene's state for a late viewer ([Hub Forwarding](#hub-forwarding)) |
| GPU programs | The capabilities `programs` and `interventions`, PROGRAM and PROGRAM_STATE, CONTROL op `intervene`, and CONTROLS key `interventions` in all three codecs. Caliper Py on both senders, the hub, and Caliper App send and forward them ([GPU Programs and Interventions](#gpu-programs-and-interventions)) |
| Programmable graphics | The capability `resources`, RESOURCE, and the instance form of PROGRAM in all three codecs. The hub forwards and retains them for late viewers. Caliper App announces `resources`, sends instances, and keeps resource versions ([Programmable Graphics](#programmable-graphics)) |
| Text parameters | The capability `text_params` and parameter type `text` up to `CALIPER_NET_PARAM_TEXT_MAX` (4,096 UTF-8 bytes without NUL) across all three codecs (`web/src/protocol/param-text.ts`, `src/host/net/wire_controls.cpp`, `python/caliper/_wire_controls.py`) |
| Interpretation RPC | The capability `interpretation`, `CONTROL` op `interpret`, and `CONTROL_REPLY` with `queued` and deferred `ok` (`result` up to 262,144 bytes) or `error` across all three codecs, `RunConnection`, `Hub`, and `InterpretationService` |
| Colormaps | All 16 live wire colormaps (`0` to `15`), generated from `scripts/shared_colors.json` |
| Viewers | Caliper App, Caliper Viewer, and Caliper JS announce `scenes` and draw every part except encoded images with one scene view. They also apply SCENE_TRANSFORMS and SCENE_CLASSES. The TypeScript client announces `scenes` and hands scenes from `<caliper-view>` and the browser page to the WebAssembly views |

Both senders of `caliper.serve()`, C++ `Session`, the hub, and Caliper App support timelines for snapshots and series ([Timelines](#timelines-text-logs-bar-charts-and-recordings)). To a peer that announces `timelines`, each sender declares `step` and `time`. Each sender stamps every SNAPSHOT and every SERIES value with the run step and wall time at the call. The hub announces `timelines`, forwards `VIEWS.timelines`, and retains and forwards SERIES stamps to viewers with `timelines`. Caliper App announces `timelines` and keeps each snapshot and series value at its stamped step. Text logs, bar charts in Caliper Py and viewers, split updates, and server recordings exist only in the codecs. Non-default scene data views and scene events are not built yet. [Versioning](#versioning) states how a receiver handles each case.

## Capability

A viewer announces `scenes` in HELLO when it draws scenes, and a producer and a hub announce it in WELCOME when they send them. A producer lists a view of kind 6 in VIEWS, and sends the scene messages, only to a peer that announced `scenes`; a SUBSCRIBE to a scene from another peer is answered with `unknown_view`. A hub announces `scenes` to the producers that connect to it. The key `static` of the scene messages comes with `scenes` alone, since a scene's state needs it while no timeline is built.

## Scene Kind

A scene is one live view: a tree of entities, named by entity paths, in one 2-D or 3-D space. Its entry in VIEWS has kind 6, an empty `sources` list and the key `scene`:

| Key of `scene` | Type | Meaning |
|---|---|---|
| `space` | string | `"3d"` or `"2d"`. Default `"3d"` |
| `up` | string | The axis a 3-D view keeps upright when it opens: `"+x"`, `"-x"`, `"+y"`, `"-y"`, `"+z"` or `"-z"`. In 2-D, the direction of y on screen, `"-y"` (image pixels) or `"+y"` (a plot). Default `"+y"` in 3-D and `"-y"` in 2-D |
| `units` | string | A unit note for display, at most 15 bytes. Nothing is converted. Default `"m"` |
| `view_camera` | object or string, optional | The camera a 3-D view opens on: an object with any of `target` (3 numbers), `distance` (above 0), `azimuth` and `elevation` (degrees, the elevation from −89 to 89), the orbit's angles read against `up`; or the entity path of a camera to look through. A viewer ignores a `view_camera` it cannot read, and one in a 2-D scene, and opens on the fit |

An **entity path** is 0 to 16 segments of `[A-Za-z0-9_.-]{1,63}` joined by `/`, at most 255 bytes, with no segment `.` or `..`. The empty path is the root, the scene's own space. An entity holds at most one batch of each part, and logging a part again at the same path replaces it.

## Dtype `u16`

| Id | Name | Item size | numpy | TypedArray |
|---|---|---|---|---|
| 6 | `u16` | 2 | `<u2` | `Uint16Array` |

`u16` carries depth images in stored units, such as millimeters, and segmentation images with class ids up to 65,535. From 3.2 a decoder checks the length of a `u16` section against its shape as it does for the other dtypes. `CaliperDType` in Caliper SDK (`sdk/include/caliper/tensor.h`) has no `u16` yet.

## Scene Data View

A subscription to a scene takes the default data view only: `data_view` absent, `{}`, or the resolved default itself. It resolves to:

```json
{"budget":{"max_extent":1024,"max_items":100000,"max_points":100000,"max_vertices":1000000},"entities":{"exclude":[],"include":["**"]}}
```

Any other data view is answered with `bad_data_view`. The producer applies the budget to points and to line segments by stride sampling, with every array of the batch sampled alike, and then sends `axes` with the batch, as a points snapshot does ([Payload axes](data-view-messages.md#payload-axes)); the other parts travel whole.

## Message Types

| Id | Name | Direction | Sections | Answer |
|---|---|---|---|---|
| `0x0070` | `scene_update` | producer to viewer or hub, hub to viewer | The arrays of one part, `stamp` | |
| `0x0071` | `scene_transforms` | producer to viewer or hub, hub to viewer | `matrices`, `stamps` or `stamp` | |
| `0x0072` | `scene_clear` | producer to viewer or hub, hub to viewer | `stamp` | |
| `0x0073` | `scene_classes` | producer to viewer or hub, hub to viewer | `stamp` | |
| `0x0074` | `text` | producer to viewer or hub, hub to viewer | `text`, `offsets`, `levels`, `stamps` or `stamp` | |
| `0x0078` | `recordings` | server to viewer | none | |
| `0x0079` | `recording_open` | viewer to server | none | `views` or `error` |
| `0x007a` | `cursor` | viewer to server | none | `time_state` |
| `0x007b` | `time_state` | server to viewer | none | |
| `0x0080` | `program` | viewer to producer or hub, hub to producer; for `resources`, also producer to viewer or hub, hub to viewer | `wgsl`, or `common`, `derive` and `draw` | `program_state` or `error`, from a producer only |
| `0x0081` | `program_state` | producer to viewer or hub, hub to viewer | none | |
| `0x0082` | `resource` | producer to viewer or hub, hub to viewer | `resource` | |

Every scene message has the keys `sub`, `view`, `seq` and `stamp_ns`, and may carry `static`, `state` and `cursor`:

| Key | Type | Meaning |
|---|---|---|
| `sub` | integer | The subscription |
| `view` | string | The scene's name |
| `seq` | integer | The producer's counter of the scene's messages; it grows with every new message of the scene, and a message sent again in a scene's state keeps its own |
| `stamp_ns` | integer | The producer's monotonic clock at the call, as in SNAPSHOT |
| `static` | boolean, optional | A static item: the scene's setup, which the producer retains. It carries no stamp. Default false |
| `state` | boolean, optional | Part of a scene's state for a new subscription. Default false |
| `cursor` | integer, optional | The generation of the TIME_STATE that a recorded message answers; unsigned 32-bit |

### Stamp

A **stamp** is T signed 64-bit integers, one per timeline in the order of their ids, from 1 to 8 (`CALIPER_NET_MAX_TIMELINES`) of them; the value −2<sup>63</sup> (`CALIPER_NET_STAMP_ABSENT`) means absent on that timeline. A scene message carries its stamp in the section `stamp`, i64 (T,), written after every other section; SCENE_TRANSFORMS may instead carry `stamps`, i64 (K, T), one stamp per entity transform. A message with `static` true carries neither. The senders of `caliper.serve()`, C++ `Session`, and the hub announce `timelines`. They declare the timelines `step` (sequence) and `time` (time, with an epoch) in VIEWS when the peer announces `timelines`. Each sender stamps every SNAPSHOT and every SERIES value with the checkpoint step at the call and the wall time in nanoseconds. A snapshot or series value thus keeps its own step when it arrives later. The in-process and shared-memory senders declare no timelines and send no stamp. A receiver checks a stamp and keeps it with the message.

### scene_update

One part of one entity. `section_count` is 0 to 8.

| Key | Type | Meaning |
|---|---|---|
| `path` | string | The entity path |
| `part` | string | `points`, `lines`, `arrows`, `boxes`, `mesh`, `image` or `camera` |
| `axes` | array, optional | For a batch the budget sampled, the payload axis of its item dim, as in SNAPSHOT |
| `items` | string, optional | The item space of 3.1 whose items the batch's rows are; only to a peer with `selection` |
| `split` | object, optional | A piece of a split update ([Split updates](#split-updates)) |

The sections and keys of each part, with N items and D = 3 in a 3-D scene or 2 in a 2-D scene and under a camera, in the order a sender writes them:

| Part | Sections | Keys |
|---|---|---|
| `points` | `positions` f32 (N, D); `colors` u8 (N, 4); `values` f32 (N,); `class_ids` i32 (N,); `radii` f32 (N,) | `color`, `radius`, `labels`, `colormap`, `flags`, `vmin`, `vmax`, `stats` |
| `lines` | `positions` f32 (V, D); `strip_lengths` i32 (S,) for strips or `indices` i32 (E, 2) for edges; `colors` u8 (V, 4), (S, 4) or (E, 4); `values` f32 (V,), (S,) or (E,) | `mode`, `color_per`, `color`, `width`, `colormap`, `flags`, `vmin`, `vmax`, `stats` |
| `arrows` | `origins` f32 (N, D); `vectors` f32 (N, D); `colors` u8 (N, 4); `values` f32 (N,) | `color`, `width`, `colormap`, `flags`, `vmin`, `vmax`, `stats` |
| `boxes` | `centers` f32 (N, D); `half_sizes` f32 (N, D); `rotations` f32 (N, 4), 3-D only; `colors` u8 (N, 4); `class_ids` i32 (N,) | `color`, `labels`, `fill`, `width`, `stats` |
| `mesh` | `positions` f32 (V, D); `indices` i32 (T, 3); `normals` f32 (V, 3); `colors` u8 (V, 4); `values` f32 (V,); `uvs` f32 (V, 2); `texture` u8 (H, W, 4) | `color`, `colormap`, `flags`, `vmin`, `vmax`, `stats` |
| `image` | `pixels`: u8 (H, W, 4) or (H, W) for `color`; f32 or u16 (H, W) for `depth`; u16 or u8 (H, W) for `segmentation`; u8 (B,) for `encoded` | `form`, `opacity`, `scale`, `cloud`, `colormap`, `flags`, `vmin`, `vmax`, `format`, `stats` |
| `camera` | none | `fx`, `fy`, `cx`, `cy`, `width`, `height`, `convention`, `plane_distance` |

| Key | Type | Meaning |
|---|---|---|
| `mode` | string | Lines, required: `segments`, where vertices 2k and 2k + 1 form segment k and V is even; `strips`, where `strip_lengths` gives the vertices of each strip, each length at least 1 and their sum V; or `edges`, where row k of `indices` is edge k from vertex `indices[k, 0]` to vertex `indices[k, 1]` |
| `color_per` | string, optional | Lines: `vertex` (default), `strip` (strips only) or `edge` (edges only), what the rows of `colors` and `values` belong to |
| `color` | `[r, g, b, a]`, optional | One color for every item, from 0 to 255 |
| `radius` | number, optional | Points: one radius for every point, in scene units; above 0. `radii` gives one per point. Without either, points are discs of a few pixels |
| `width` | number, optional | Lines, arrows and box edges: the width in pixels, above 0. Default 2. A camera's `width` is its image width instead |
| `labels` | array of strings, optional | Points and boxes: 1 to 4,096 strings of at most 63 bytes, one for all items or one per item |
| `fill` | boolean, optional | Boxes: also draw translucent faces |
| `colormap`, `flags`, `vmin`, `vmax` | | As in SNAPSHOT: the colormap of `values`, or of a depth image, and its range |
| `stats` | array, optional | `[values min, values max, x min, x max, y min, y max, z min, z max]`, computed on the producer's device; z is 0 in 2-D and the values entries are 0 without `values`. A depth image's are `[min, max]` of its depths in scene units. A non-finite entry is null |
| `form` | string | Images, required: `color`, `depth`, `segmentation` or `encoded` |
| `opacity` | number, optional | Images: from 0 to 1 |
| `scale` | number, optional | Depth images: scene units per stored unit, above 0 |
| `cloud` | boolean, optional | Depth images: also draw the back-projected point cloud |
| `format` | string | Encoded images, required: `jpeg` or `png`. The frame is at most 16 MiB |
| `fx`, `fy` | number | Cameras, required: the focal lengths in pixels, above 0 |
| `cx`, `cy` | number | Cameras, required: the principal point in pixels |
| `width`, `height` | integer | Cameras, required: the image size, from 1 to 8,192 pixels |
| `convention` | string | Cameras, required: `rdf` (x right, y down, z forward) or `rub` (x right, y up, looking along −z) |
| `plane_distance` | number, optional | Cameras: how far in front of the camera its image plane is drawn, in scene units, above 0 |

The first array of each part is required, and so are `vectors` of arrows, `half_sizes` of boxes, `strip_lengths` of strips and `indices` of edges; the other sections are optional. An item's color comes from `colors`, else from `values` through the colormap, else from its class id, else from `color`, else from the viewer's default; `colors` and `values` together are refused, and a mesh takes at most one of `colors`, `values` and `uvs`, with `uvs` and `texture` together or not at all. A mesh without `indices` takes each three vertices as a triangle, so V is a multiple of 3. Index values are never checked by a receiver: an index out of range draws as the last vertex, by the index-clamp contract. An image and a texture are at most 8,192 pixels on a side. A camera part carries no array. N, V, T and E are at most 4,194,304 for points, vertices, triangles and edges, and N and S at most 1,048,576 for arrows, boxes and strips.

### Piece Form

A viewer that announces `scene_pieces` beside `scenes` receives every drawable batch in the piece form. The producer also announces this capability. A peer without it receives scene structure only: cameras, transforms, class tables, and clears. New senders never emit per-shape arrays. The array sections above describe the read-only form of saved recordings.

In the piece form, the arrays of the batch travel as the RESOURCE versions of a scene program ([`resource`](#resource)), and the SCENE_UPDATE that follows them names them. A scene program is an instance of the part's library piece, which every viewer that announces `scene_pieces` has built in. Its id is `scene.` followed by 1 to 9 decimal digits, a form that no program of a blueprint can take, because the id of a blueprint program has no dot. The producer gives each scene, entity path and part its own scene program, and keeps it. The `step` of such a RESOURCE is the run's step at the call, or 0 before the first step. A version of more than 8 MiB travels as RESOURCE parts, as the versions of other programs do. The producer sends the RESOURCE versions of the batch and then its update on the same subscription, one frame after the other, and the scene's state for a new subscription sends each held batch the same way.

| Key | Type | Meaning |
|---|---|---|
| `program` | string | The scene program whose versions came just before the update |
| `piece` | object | The library piece: `name` (the library piece below) and `version` (1), with an optional `hash` |
| `resources` | object | Each resource id of the piece, with the count of the version that came before the update |
| `arrays` | array of strings | The arrays of the part that the batch held, in the order of the table above, from the part's first array |

The update in the piece form carries every key of its part as before, and `axes` and `items`, but no array section and no `split`. A decoder checks, after `items`, the keys `program`, `piece` (whose name must fit the part), `resources` and `arrays`, then refuses `split`, then checks the part's keys, then that an image's `form` fits its piece, then that no section of the part's arrays is present, and last the stamp.

The resources hold the bytes that the piece's derive half writes, and the producer writes them from its arrays without a derive pass:

| Piece | Resource | Element | Bytes of One Element |
|---|---|---|---|
| `points@1` | `points` | x, y and z as f32 (z is 0 in 2-D), the radius as f32 (the row's from `radii`, else `radius`, else 1), then a u32: the packed RGBA of `colors` (r, g, b and a from the low byte), else the bits of the f32 of `values`, else the class id of `class_ids`, else the bits of a NaN; then the row as u32 and 8 bytes of zero | 32 |
| `lines@1` | `segments`, `picks`, `info` | Expanded endpoints with color bits; source indices; value range and flags | 32, 8, 12 |
| `arrows@1` | `arrows`, `info` | Origin, color bits, vector, source index; value range and flags | 32, 12 |
| `boxes@1` | `boxes`, `names` | Center, half size, rotation, colors, source index, label index; host labels remain in update keys | 64, 64 |
| `mesh@1` | `vertices`, `attributes`, `info`, `faces`, `tex` | Position, value, normal, color; source index and UV; alpha flag; clamped indices; RGBA texture | 32, 12, 4, 4, 4 |
| `depth@1` | `pixels`, `info` | Scaled f32 bits in an `r32uint` texture; size, identity pose, finite range | 4, 96 |
| `segmentation@1` | `pixels`, `palette`, `info` | Class IDs in an `r32uint` texture; 65,536 class colors; size and identity pose | 4, 4, 80 |
| `image@1` | `pixels` | The texels of an `rgba8unorm` texture whose `width` and `height` are the image's, one packed RGBA a pixel, row by row; a gray image repeats its value in red, green, and blue with alpha 255 | 4 |
| `image@1` | `info` | The width, the height, the channels (1 or 4) and 0 as u32, then the identity as four columns of four f32 | 80 |

Lines also carry bounded `source_*` buffers for the arrays listed in the update. Expanded segments cannot preserve unused indexed vertices or one-position strips. These buffers preserve bounds, selection, and labels. Each buffer uses its original row stride and count.

Points and boxes retain `source_class_ids` beside explicit colors. Depth pixels hold f32 values in scene units, with `scale` set to 1. This canonical form needs no duplicate source texture. The fourth size word in depth `info` is 4.

In segmentation `info`, that word records the original pixel width in bytes. The viewer validates these host resources and excludes them from draw inputs.

Encoded PNG and JPEG calls become `image@1` texture resources after bounded decode on the producer network thread. The update then has `form` `color`. Malformed or oversized images produce a warning and no drawable update.

A viewer keeps the newest version of each resource of each scene program, apart from the resources of other programs, and takes them with the update that names them, when their counts match `resources`. It drops an update whose versions did not come, and notes it in the scene view. It rebuilds the arrays from the bytes in the dimension of the entity's rows, writes the class colors from the scene's class table into the bits of a class id, and draws the received bytes with its own library piece of that name and version.

### scene_transforms

The entity transforms of up to 1,024 entities of one scene, each a 4 × 4 matrix.

| Key or section | Meaning |
|---|---|
| `paths` | The K entity paths, 1 to 1,024 of them, distinct, never the root |
| Section `matrices` f32 (K, 16) | Row k is the entity transform of `paths[k]`, column-major, the layout of the geometry service's instance poses |
| Section `stamps` i64 (K, T) or `stamp` i64 (T,) | Each entity transform's stamp, or one for all |

A static entity transform travels in a message of its own with `static` true. SCENE_CLEAR with `parts` `["transform"]` removes one.

### scene_clear

| Key | Type | Meaning |
|---|---|---|
| `path` | string | The entity to clear |
| `recursive` | boolean, optional | Its subtree too. Default false |
| `parts` | array of strings, optional | Only these parts: a part of SCENE_UPDATE or `transform`. Default all |
| `reset` | boolean, optional | Empty the whole scene, static items included. Only with `path` `""`, and only as the first message of a scene's state |

A clear removes the parts it names from its entity, or its subtree, and leaves static parts unless it is itself static.

### scene_classes

| Key | Type | Meaning |
|---|---|---|
| `classes` | array of objects | At most 4,096 entries in ascending `id` order without repeats: `id` 0 to 65,535, `label` of at most 63 bytes, `color` `[r, g, b, a]` |

The table replaces the scene's table whole; an empty list empties it.

## Scene State for a New Subscription

When a subscription to a scene opens, the producer first sends the scene's state, each message with `state` true: SCENE_CLEAR with `path` `""` and `reset` true; SCENE_CLASSES, when the scene has a class table; SCENE_TRANSFORMS of every entity that has an entity transform, the static ones and the others in separate messages; then a SCENE_UPDATE of every camera and every batch it holds, in the byte order of their paths and, within a path, in the order of the parts in the table above. It holds the class table, the entity transforms, the cameras and every static item, which it copies once at the call even while nothing is attached, and the newest batch it still has of each other entity part, which exists only for the batches it sent while some subscription was open. A viewer draws an entity whose batch was not held from its next update.

## Flow Control

The rules of [Flow control](wire-protocol.md#flow-control) hold, with these additions:

- Per subscription, a sender keeps at most one pending SCENE_UPDATE for each entity path and part, which a newer one replaces. Pending entity transforms merge into one SCENE_TRANSFORMS, the newest per path and the static ones apart, and a newer SCENE_CLASSES replaces a pending one.
- A scene's state goes before any later message of that scene, and a SCENE_CLEAR is never dropped; it drops the pending updates and entity transforms it clears that were queued before it.
- `max_rate` applies to each entity part of a scene. Entity transforms, cameras, class tables and clears are not limited.
- Among pending data, series go first, then scene messages, then snapshots. The native sender in Caliper Py queues its scene messages as control frames, with at most two frames queued at once. Thus they still coalesce in the producer while a viewer drains slowly.

## Hub Forwarding

The hub announces `scenes` to producers and viewers. It removes the views of kind 6 from the VIEWS it sends to a viewer without `scenes`, and refuses that viewer's SUBSCRIBE to one with `unknown_view`. It forwards the scene messages to the viewers of the producer subscription, rewriting `sub` and sharing the payload sections, with the flow control above per viewer. Of the messages that go to a viewer in order, clears and states, it keeps at most 2 × `CALIPER_NET_MAX_BATCHES` waiting: a reset drops what waits before it, and past that bound the hub's own state replaces what waits. For a late viewer it keeps, per producer subscription, the newest batch of each entity part, the class table and the newest entity transform of each entity, a clear removing what it clears and a reset all of it, and sends them as the scene's state, opened by its own SCENE_CLEAR with `reset`. A viewer's pending entity transforms merge into one SCENE_TRANSFORMS, the newest per entity, and a camera and a class table are not held to the viewer's `max_rate`. The hub puts the pieces of a split update together before it forwards them, and then sends and keeps them as one update, in order and replaced only as a whole; it drops a piece whose piece 0 it does not hold. The hub announces `scene_pieces` to producers and viewers. It keeps the newest RESOURCE version of each scene program apart from its program route, and the update in the piece form that names it takes it into one bundle, which the hub then forwards, keeps, replaces and clears as one update, the RESOURCE frames first and as they came. It drops an update whose versions did not come before it. It sends a bundle only to a viewer that announced `scene_pieces`. What it keeps counts toward its budget of retained bytes. Over that budget, or past `CALIPER_NET_MAX_BATCHES` batches of one scene, it forgets a scene's state, even one that viewers watch; they keep receiving the scene, and when a later viewer subscribes, the hub subscribes again at the producer, whose fresh state reaches that viewer.

## Limits

| Constant | Value | Meaning |
|---|---|---|
| `CALIPER_NET_PATH_MAX` | 255 | Bytes of an entity path |
| `CALIPER_NET_PATH_SEGMENTS_MAX` | 16 | Segments of an entity path |
| `CALIPER_NET_UNITS_MAX` | 15 | Bytes of a scene's unit note |
| `CALIPER_NET_MAX_ENTITIES` | 1,024 | Entities of a scene, which the producer enforces |
| `CALIPER_NET_MAX_BATCHES` | 2,048 | Batches of a scene, which the producer enforces |
| `CALIPER_NET_MAX_BATCH_POINTS` | 4,194,304 | Points, line vertices, index-pair edges, mesh vertices and triangles of a batch |
| `CALIPER_NET_MAX_BATCH_ITEMS` | 1,048,576 | Arrows, boxes and line strips of a batch |
| `CALIPER_NET_MAX_LABELS` | 4,096 | Labels of a batch, each of at most 63 bytes |
| `CALIPER_NET_MAX_CLASSES` | 4,096 | Entries of a class table |
| `CALIPER_NET_MAX_CLASS_ID` | 65,535 | The largest class id |
| `CALIPER_NET_MAX_IMAGE_SIDE` | 8,192 | Pixels on a side of an image or a texture |
| `CALIPER_NET_MAX_ENCODED_BYTES` | 16,777,216 | Bytes of an encoded frame |
| `CALIPER_NET_MAX_TRANSFORMS` | 1,024 | Entity transforms in one SCENE_TRANSFORMS |
| `CALIPER_NET_MAX_TIMELINES` | 8 | Values of a stamp |
| `CALIPER_NET_STAMP_TEXT_MAX` | 20 | Characters of stamp text |
| `CALIPER_NET_MAX_PIECES` | 16 | Pieces of a split update |
| `CALIPER_NET_MAX_UPDATE_BYTES` | 536,870,912 | Bytes of a whole split update |
| `CALIPER_NET_MAX_INCOMPLETE_UPDATES` | 2 | Incomplete split updates a receiver holds per subscription |
| `CALIPER_NET_TEXT_LINE_MAX` | 4,096 | Bytes of a text line |
| `CALIPER_NET_TEXT_MAX_LINES` | 65,536 | Lines in one TEXT |
| `CALIPER_NET_TEXT_RETAIN_MIN` | 4,096 | Lines a producer retains per text log, at least |
| `CALIPER_NET_MAX_BARS` | 4,096 | Bars of a snapshot |
| `CALIPER_NET_MAX_RECORDINGS` | 1,024 | Recordings in RECORDINGS |
| `CALIPER_NET_MAX_RECORDED` | 64 | Recorded data views of a view in VIEWS |
| `CALIPER_NET_MAX_CURSOR_STEP` | 1,000 | Positions a CURSOR `step` moves, either way |
| `CALIPER_NET_CURSOR_RATE_HZ` | 30 | CURSOR messages a viewer sends a second, at most |
| `CALIPER_NET_TIME_STATE_RATE_HZ` | 30 | TIME_STATE messages a server sends a second while playing, at most |
| `CALIPER_NET_MAX_SPEED` | 64 | The fastest playback; the slowest, `CALIPER_NET_MIN_SPEED`, is 1/16 |
| `CALIPER_NET_RECORDING_LINGER_MS` | 600,000 | How long an opened recording without viewers stays listed |
| `CALIPER_NET_SCENE_DEFAULT_MAX_ITEMS` | 100,000 | Default `max_items` of a scene data view |
| `CALIPER_NET_SCENE_LIMIT_MAX_ITEMS` | 1,048,576 | Largest `max_items` |
| `CALIPER_NET_SCENE_DEFAULT_MAX_VERTICES` | 1,000,000 | Default `max_vertices` |
| `CALIPER_NET_SCENE_LIMIT_MAX_VERTICES` | 4,194,304 | Largest `max_vertices` |
| `CALIPER_NET_SCENE_DEFAULT_MAX_EXTENT` | 1,024 | Default `max_extent` |
| `CALIPER_NET_SCENE_LIMIT_MAX_EXTENT` | 8,192 | Largest `max_extent` |

A scene batch can hold up to `CALIPER_NET_MAX_UPDATE_BYTES` (512 MiB), and Caliper Py refuses a larger batch at the call. In the piece form (`scene_pieces`), Caliper Py splits each resource above 8 MiB into RESOURCE parts. Each buffer resource holds up to 128 MiB (`CALIPER_NET_RESOURCE_VERSION_MAX_BYTES`), and each texture resource holds up to 256 MiB (`CALIPER_NET_RESOURCE_TEXTURE_VERSION_MAX_BYTES`). For array-form SCENE_UPDATE messages above 64 MiB, `caliper._wire.split_update` splits an update into up to `CALIPER_NET_MAX_PIECES` (16) pieces.

## Error Codes and Check Order

| Code | Meaning |
|---|---|
| `unknown_recording` | RECORDING_OPEN named a recording the server does not list |
| `bad_recording` | The recording's file failed a check of the recording format |
| `not_seekable` | CURSOR for a session without a recording the server holds |
| `bad_cursor` | CURSOR with malformed stamp text, a field of its op missing or out of range, an unknown timeline, or `follow` on an ended session |

A scene message that breaks this page is answered with ERROR `bad_request`, as any invalid message. The three codecs check a message's keys and sections in the same order, so that all of them answer a frame with the same code: the common keys (`sub`, `view`, `seq`, `stamp_ns`), then for SCENE_UPDATE `path` and `part`, then `static`, `state`, `cursor`, `axes` and `items`, then the part's keys in the order of the table, then its sections in the order of the table, and last the stamp.

## Versioning

A receiver of this version handles the rest of the 3.2 draft by the rules of [Versioning](wire-protocol.md#versioning):

| What arrives | What the receiver does |
|---|---|
| A piece of a split update (the key `split`) at a viewer that does not assemble them yet | Ignores the message and answers ERROR `unsupported` |
| A part or form that the viewer does not draw yet (the native and Caliper Web scene views draw all except encoded images) | Ignores the message, answers ERROR `unsupported`, and notes it in the scene view |
| An update in the piece form whose RESOURCE versions did not come just before it, or whose piece, version or resource layout the viewer does not have | Drops the update and says so in the scene view |
| A section the viewer does not use, such as `stamp` | Ignores the section, says so in the scene view, and draws the rest of the message |
| An unknown part, a bad entity path, a section of the wrong dtype or shape, strip lengths that do not add up, or a batch over a limit | Answers ERROR `bad_request` |

A 3.1 peer does not announce `scenes`, thus it receives no scene view and no scene message. A 3.1 decoder finds the 3.2 frames well formed, with their message types unknown to it. Caliper Py sends drawable batches in the piece form (`scene_pieces`). A viewer that announces `scenes` without `scene_pieces` receives scene structure only: cameras, entity transforms, class tables, and clears. This rule applies both directly from Caliper Py and behind a hub. Codecs and `SplitUpdates` continue to decode and assemble per-shape and split updates.

## Readings of the Draft

Where the draft of 3.2 is silent or ambiguous, this version reads it as follows:

| Point | Reading |
|---|---|
| The number of values of a stamp | From 1 to `CALIPER_NET_MAX_TIMELINES` |
| `labels` | Always an array: one string for all items, or one per item |
| `stats` | Accepted on every part but `camera`, since the scene view fits its camera to the bounds; a depth image's are its range in scene units |
| Image keys | One list for every form; a receiver uses the keys that apply to the form |
| `format` of an encoded image and `convention` of a camera | Required, as the draft lists them without "optional" |
| `cx` and `cy` of a camera | Required. Caliper Py fills the image center |
| An entry of the class table | `id`, `label`, and `color` are all required. Caliper Py fills a color from the categorical palette when the script gives none |
| `normals` of a mesh | (V, 3) in every space |
| An empty class table, an empty batch | Well formed: they empty the table or remove the part |
| The keys `first` and `rows` of `split` | Objects from array names to rows, so that a piece names the arrays it holds; the stamp is not cut and travels whole in every piece |
| The order of the pieces | A sender sends piece 0 first; a receiver drops a piece of an update whose piece 0 it does not hold |
| CURSOR | A missing or wrong `request_id` or `op` is `bad_request`; any other field of the op, `bad_cursor`. Fields of other ops are dropped, and `count` of `step` is required |
| A decimated series | `indices` and `decimated` go together, and its values need not follow `start` one by one |
| `static` and stamps | A static item carries no stamp section; TEXT and CONTROLS carry no `static`, as drafted |
| TIME_STATE | `cursor` is always written, null while following and stamp text otherwise |
| An empty snapshot | Carries no section at all |
| An image's `opacity`, `scale` and `cloud` when absent | The scene view takes the scene model's defaults: opacity 1, or 0.5 for segmentation; scale 1 for f32 depths and 0.001 for u16; a cloud for a depth image under a camera |

## Timelines, Text Logs, Bar Charts and Recordings

The codecs build all of these parts of the draft. Senders and the hub send timelines and stamps on SNAPSHOT and SERIES frames, while no producer or server sends text logs, bar charts, or recordings yet. Each belongs to a capability, which a peer announces as it does `scenes`:

| Capability | Adds |
|---|---|
| `timelines` | The VIEWS key `timelines`; the section `stamp` of SNAPSHOT and CONTROLS, `stamp` or `stamps` of SERIES and TEXT; the key `static` of SNAPSHOT |
| `text` | The kind `text` (7) and TEXT |
| `bars` | The kind `bars` (8), a SNAPSHOT of that kind |
| `recordings` | RECORDINGS, RECORDING_OPEN, CURSOR and TIME_STATE; the session key `recording`; the VIEWS key `recorded`; the keys `cursor` and `empty` of data messages; the SERIES section `indices` and key `decimated` |

### Timelines and Stamps

VIEWS may carry `timelines`: 2 to 8 objects `{"name", "kind", "epoch"}` in the order of their ids, `name` 1 to 63 bytes of `[A-Za-z0-9_.-]` and unique, `kind` `sequence` or `time`, `epoch` an optional boolean; the first two are `step` (sequence) and `time` (time). A stamp has one value per timeline. SNAPSHOT and CONTROLS take the section `stamp` i64 (T,); SERIES takes `stamps` i64 (M, T), a stamp per value, or `stamp` i64 (T,) for all; a SNAPSHOT with `static` true carries no stamp. **Stamp text**, where a stamp value travels in metadata, is decimal digits with an optional leading minus, at most 20 characters, within the signed 64-bit range, such as `"1763200000123456789"`.

### `text`

New lines of a text log of kind 7, appended as a series' values are. `section_count` is 3, or 4 with a stamp section.

| Key or section | Meaning |
|---|---|
| `sub`, `view`, `stamp_ns` | As in SERIES |
| `start`, `total` | The absolute index of the first line, and the lines appended so far; `start` + M ≤ `total` |
| `dropped` | Optional: lines before `start` that the sender no longer held |
| `cursor` | Optional, as in the scene messages |
| Section `text` u8 (L,) | The lines' UTF-8 bytes, concatenated |
| Section `offsets` i32 (M + 1,) | Line i is bytes `offsets[i]` to `offsets[i + 1]`; `offsets[0]` is 0, `offsets[M]` is L, and they never decrease |
| Section `levels` u8 (M,) | 0 debug, 1 info, 2 warning, 3 error |
| Section `stamps` i64 (M, T) or `stamp` i64 (T,) | The lines' stamps |

M is 1 to 65,536, and each line is at most 4,096 bytes of valid UTF-8. A text log's data view is a series': `{"budget": {"max_backfill": n}}`.

### Bar Charts

A bar chart is a SNAPSHOT of kind 8 with the section `data` f32 (B,), 1 ≤ B ≤ 4,096, and optionally the section `colors` u8 (B, 4), `labels`, exactly B strings of at most 63 bytes, `horizontal`, a boolean, and `stats` `[min, max]`. Its data view is a histogram's with exactly one kept dim of at most 4,096 positions, and its payload axis is that dim.

### Split Updates

An update whose frame would pass 64 MiB travels as 2 to 16 SCENE_UPDATE pieces with the same `path`, `part`, `seq` and stamp and the key `split`:

| `split` key | Meaning |
|---|---|
| `update` | The producer's counter of split updates in the scene |
| `piece`, `pieces` | This piece's number from 0, and the number of pieces, 2 to 16 |
| `first` | An object from the name of each array section of this piece to the first row of the whole array that it holds |
| `rows` | Piece 0 only: an object from the name of each array of the update to its rows |

A piece holds a contiguous range of rows of some arrays, cut along their first axis, and the stamp whole; piece 0 carries the part's keys. The codecs check a piece's `split` and that `first` names exactly its arrays, and put the update together: `SplitUpdates` in Python and TypeScript and `wire::SplitUpdates` in C++ allocate each array when its first rows arrive, refuse a whole update over 512 MiB (`CALIPER_NET_MAX_UPDATE_BYTES`), overlapping rows, a piece twice or a piece that differs from piece 0, and check the whole update as an unsplit one once every piece and row has arrived. A newer update of the same entity part discards an incomplete one, and at most 2 incomplete updates are held per subscription, the oldest going first. In Caliper Py, `caliper._wire.split_update` creates these pieces for array-form updates and recording fixtures. Production senders use RESOURCE parts.

### Recording Messages

| Message | Keys |
|---|---|
| RECORDINGS | `recordings`: at most 1,024 objects with `id` (1 to 63 bytes of `[A-Za-z0-9._-]`), `title`, `script`, `bytes`, `items`, `created_unix_ms` and `ended_unix_ms` (integers or null), `complete`, and `timelines`, each `{"name", "kind", "epoch", "min", "max"}` with `min` and `max` as stamp text |
| RECORDING_OPEN | `request_id` (uint32) and `recording`, a recording's id |
| CURSOR | `request_id`, `op` (`seek`, `play`, `pause`, `step` or `follow`); `seek` takes `timeline` and `value` (stamp text); `play` takes `timeline`, and optionally `speed` (1/16 to 64), `pace` (`recorded` or `even`) and `loop` (`[start, end]` as stamp text, start ≤ end, or null); `step` takes `timeline` and `count` (−1,000 to 1,000, not 0) |
| TIME_STATE | `session`, `generation` (uint32), `state` (`following`, `paused` or `playing`), `timeline`, `cursor` (stamp text, null exactly while following), `ranges` (an object from timeline names to `[min, max]` stamp text), `live`; optionally `request_id`, `speed`, `pace` and `loop` |

A session in SESSIONS may carry `recording`, `{"id", "seekable", "complete"}`. A view in VIEWS may carry `recorded`, at most 64 resolved data views. SNAPSHOT, SERIES, TEXT and the scene messages may carry `cursor`, the generation of the TIME_STATE they answer; a SNAPSHOT with `empty` true carries no section; SERIES may carry the section `indices` i64 (M,), the absolute index of each value of a decimated series, with the key `decimated`, the bucket size.

## GPU Programs and Interventions

An agent writes a GPU program in WGSL over a live tensor of a training script, and the script runs it on the GPU every few steps. The program's outputs come back as SCENE_UPDATE and SNAPSHOT messages that exist already. Two capabilities guard the additions:

| Capability | Adds |
|---|---|
| `programs` | PROGRAM and PROGRAM_STATE, and the SNAPSHOT key `cadence` |
| `interventions` | The CONTROLS key `interventions` and the CONTROL op `intervene` ([Run control messages](run-control-messages.md#interventions)) |

Caliper Py announces both only while `caliper.watch(model, optimizer)` is active, and only beside `controls`. A peer that connected before that call does not get them. A viewer sends PROGRAM only to a server that announced `programs`, and through a hub only to a session whose producer announced it. A PROGRAM needs the same permission as CONTROL: a server that does not allow control answers it with ERROR `forbidden`.

The wire protocol says that no message carries code. PROGRAM is the one exception. Its WGSL runs only on the GPU, after the sandbox checks of the script, with each tensor bound read-only, and never on the CPU.

### `program`

PROGRAM installs, replaces or removes one program. A `set` carries one section, `wgsl`, of dtype u8 and shape (B,): the source as UTF-8, 1 to 65,536 bytes. A `remove` carries no section.

| Key | Type | Meaning |
|---|---|---|
| `request_id` | integer (uint32) | Chosen by the viewer, echoed by PROGRAM_STATE or ERROR |
| `op` | string | `set` or `remove` |
| `id` | string | 1 to 55 bytes of `[a-z0-9_-]` that start with a letter, so that the view `program.<id>` fits a view name |
| `declaration` | object | `set` only: the program declaration without `wgsl` |
| `scene` | string | `set` of a geometry output only: the scene name of the target panel |
| `sha256` | string | `set` only: the SHA-256 of the source, 64 lowercase hex digits |

The codecs check the parts of the declaration that size a buffer in the script, in this order: `output` with `kind` (`geometry` or `pixels`); for geometry, `part` (`points` or `lines`), `max_count` (1 to 1,000,000), `arrays` (unique names of `positions`, `colors`, `values` and `radii`, with `positions`) and an optional `entity` path; for pixels, `width` and `height` (1 to 2,048) and an optional `format` (`rgba8unorm`); then `inputs` (at most 8 objects `{var, source}`, `source` 1 to 255 bytes), `limits` (`time_ms` above 0 and at most 50, `memory_mb` 1 to 512, `every` 1 to 10,000), `workgroups` (three integers from 1 to 65,535) and `entry`. The script checks the hash against the source and refuses a mismatch with ERROR `bad_request`. Its sandbox checks the rest before any run.

### `program_state`

PROGRAM_STATE carries no section. The script sends one after each PROGRAM, with its `request_id`, and one without `request_id` after a change of a state and at most twice a second while a program runs. A viewer that attaches also gets one, so that it can remove the programs it no longer wants.

| Key | Type | Meaning |
|---|---|---|
| `request_id` | integer (uint32), optional | The PROGRAM it answers |
| `step` | integer, optional | The script's step |
| `step_ms` | number, optional | The base step time in milliseconds |
| `programs` | array of objects | At most 16 status items with unique ids, in the order of installation |

A status item has the keys of the status item of `program.status` without `host`: `id`, `kind` (`geometry`, `pixels`, `tensor`, `operator` or `piece`) and `state` (`waiting`, `review`, `compiled`, `running`, `refused` or `stopped`) are necessary. `every` and `every_min` (1 to 10,000), `last_pass_ms`, `median_pass_ms`, `last_cost_ms`, `step_ms`, `overhead_share` and `passes_per_s` (numbers of at least 0), `last_step`, `runs`, `failed_passes`, `memory_bytes` and `memory_limit_bytes` (integers from 0 to 2^53 − 1), `error`, `warning` and `last_failure` (each `{code, message, line, column}`) and `sha256` (empty or 64 hex digits) are optional and null when unknown. A script that cannot load the producer runtime answers with a refused item of code `program.unavailable`.

`failed_passes` counts the GPU passes that the driver ends with an error. `last_failure` keeps the newest GPU diagnostic after `error` clears. Its optional `occurrence` increases for each failure that affects this program, including a device loss during another program's pass. The app can report a failure when recovery occurs between status updates.

A server refuses a PROGRAM with a non-fatal ERROR that names it in `in_reply_to` and `request_id`:

| Code | Cause |
|---|---|
| `unsupported` | The viewer or the producer did not announce `programs`, or the session has ended |
| `forbidden` | The server does not allow control, or the token may only watch |
| `not_attached` | The viewer of a hub is not attached to a session |
| `bad_request` | The message breaks this page, or `sha256` is not the hash of the source |

A hub maps the `request_id` of a PROGRAM as it maps the one of a CONTROL, and keeps the latest PROGRAM_STATE without `request_id` for a viewer that attaches later. The script removes every program when no viewer with `programs` stayed connected for 5 seconds, and the app sends each program again after it attaches.

### Snapshot Cadence

The script runs the programs, the snapshots of the subscribed views and the chunks of the watched series at the passes of one cadence, which keeps their overhead inside a share of the training time: 2 % while a viewer subscribes, 4 % for programs alone. To a peer with `programs`, a SNAPSHOT taken at a pass may carry the key `cadence`, an object with these members:

| Key | Type | Meaning |
|---|---|---|
| `every` | integer | Steps between two passes of the cadence |
| `passes_per_s` | number or null | Passes that took something, a second, over the last 8 |
| `step_ms`, `pass_ms` | number or null | The measured time of a step without a pass, and the overhead of a pass |
| `share` | number or null | The measured share of the training time that the passes take |
| `budget` | number | The share that the cadence keeps to, 0.02 while a viewer subscribes |
| `limit` | string | `budget` when the passes come less often than the views ask, `floor` for a pass of cheap views on their own, `rate` when the views' own rate sets the pace |

A reader that does not know the key ignores it.

### Program Limits

| Constant | Value | Meaning |
|---|---|---|
| `CALIPER_NET_MAX_PROGRAMS` | 16 | Programs of a producer, and status items of PROGRAM_STATE |
| `CALIPER_NET_PROGRAM_ID_MAX` | 55 | Bytes of a program id |
| `CALIPER_NET_PROGRAM_SOURCE_MAX` | 65,536 | Bytes of the section `wgsl` |
| `CALIPER_NET_PROGRAM_STATE_RATE_HZ` | 2 | Unrequested PROGRAM_STATE messages a second, at most |
| `CALIPER_NET_PROGRAM_MAX_INPUTS` | 8 | Inputs of a declaration |
| `CALIPER_NET_PROGRAM_MAX_COUNT` | 1,000,000 | The largest `max_count` of a geometry output |
| `CALIPER_NET_PROGRAM_SIDE_MAX` | 2,048 | The largest `width` and `height` of a pixels output |
| `CALIPER_NET_PROGRAM_TIME_MS_MAX` | 50 | The largest `time_ms` |
| `CALIPER_NET_PROGRAM_MEMORY_MB_MAX` | 512 | The largest `memory_mb` |
| `CALIPER_NET_PROGRAM_EVERY_MAX` | 10,000 | The largest `every`, and the largest cadence |
| `CALIPER_NET_PROGRAM_WORKGROUPS_MAX` | 65,535 | The largest count of each of the three `workgroups` |
| `CALIPER_NET_TENSOR_NAME_MAX` | 255 | Bytes of an input's `source` |
| `CALIPER_NET_POINT_MAX` | 255 | Bytes of an intervention point |
| `CALIPER_NET_MAX_POINTS_LISTED` | 4,096 | Points in the CONTROLS key `interventions` |
| `CALIPER_NET_MAX_INTERVENTIONS` | 64 | Interventions in the CONTROLS key `interventions` |

## Programmable Graphics

An agent declares a whole graphic as a piece: a manifest and WGSL files with a derive half, which runs in the training script, and a draw half, which runs in the viewer. A program of an instrument is an instance of a piece. The capability `resources` adds the instance form of PROGRAM and the message RESOURCE, which carries the arrays that the derive half publishes. Caliper Py announces `resources` only beside `programs`, under `caliper.watch(model, optimizer)`. A viewer that draws pieces announces it in HELLO, and a hub announces it to producers and to viewers.

### Instance Form of `program`

A PROGRAM `set` that holds the key `piece` installs an instance of a piece. It has no `declaration`, `scene` or `sha256` and no section `wgsl`. A viewer sends it only to a producer that announced `resources`, else the producer or the hub answers with ERROR `unsupported`.

| Key | Type | Meaning |
|---|---|---|
| `piece` | object | The pin: `name` (`[a-z][a-z0-9_]*`, 1 to 32 bytes), `version` (1 to 1,000,000), `hash` (`sha256:` and 64 lowercase hex digits), and optional `from` (`library`, `workspace` or `inline`) |
| `manifest` | object | The piece's manifest, which the receiver checks before it runs a half |
| `bind` | object, optional | At most 8 inputs, each a WGSL name with `live:<tensor>` (a name of 1 to 255 bytes) or `program:<id>/<resource>` |
| `params` | object, optional | 1 to 16 parameter values, as in the op `params` |
| `panel` | string, optional | The scene panel that the draw half writes, 1 to 63 bytes |
| `segments` | array, optional | At most 16 objects `{part, first_line, lines}` that give the lines of each lib module and of `common.wgsl` in the section `common`, with `first_line` from 1 |

The sections are UTF-8 text of dtype u8 and shape (B,), with the imports resolved. `common` holds the lib modules and `common.wgsl`, 1 to 589,824 bytes. `derive` and `draw` hold the halves, 1 to 65,536 bytes each. An instance carries `derive` or `draw` or both, and each receiver composes the prelude and the generated header itself.

The producer also sends this form to each viewer that announced `resources`, so that a viewer gets each draw half from the same place as its resources. It sends each installed instance with `request_id` 0 and all three sections when the viewer attaches and after each install, because the pin's hash covers `derive.wgsl` and a viewer can check the hash only with that text. It sends PROGRAM `remove` with `request_id` 0 after a removal. A viewer does not answer these messages. PROGRAM_STATE gives an instance the status kind `piece`.

### `resource`

RESOURCE carries one version of one published resource of a program: the elements that the derive half wrote at one pass of the run's cadence. The producer sends it only to a viewer or a hub that announced `resources`. One message carries one resource, thus a large resource does not hold a small one back.

| Key | Type | Meaning |
|---|---|---|
| `program` | string | The program's id |
| `resource` | string | The resource's id, a WGSL name of 1 to 63 bytes that does not start with `__` |
| `step` | integer | The run's step at the pass, from 0 to 2^53 − 1: the step stamp of the version |
| `count` | integer (uint32) | The valid elements |
| `stride` | integer | The bytes of one element, a multiple of 4 from 4 to 256 |
| `width`, `height` | integer, optional | A texture's size, 1 to 8,192 each, both or neither. A texture has a stride of 4 and a `count` that is the number of 32-bit words of its texels |
| `format` | string, optional | A texture's format: `rgba8unorm`, `r8unorm` or `r32uint`. It needs `width` and `height`, and `rgba8unorm` is the default when it is absent. The `count` is `width` times `height` for `rgba8unorm` and `r32uint`, and `width` times `height` plus 3, divided by 4 and rounded down, for `r8unorm` |
| `element` | string, optional | The type of the elements of a buffer of narrow elements: `u8` or `u16`. It needs `elements` and does not go with `width` |
| `elements` | integer (uint32), optional | The exact number of narrow elements, with `element`. The stride is 4, and the `count` is `elements` times the bytes of one element (1 for `u8`, 2 for `u16`), plus 3, divided by 4 and rounded down |

The section `resource` is of dtype u8 and shape (B,), and B is exactly `count` times `stride`, at most 67,043,328 bytes. A counted buffer with no valid element has `count` 0 and an empty section. The codecs check the keys in the order of the table, then that `count` is at most 67,043,328 divided by `stride`, and only then the section's length, thus no product of two values from the network can wrap. A texture's bytes are its texels in row order, packed into 32-bit words: one `rgba8unorm` or `r32uint` texel in each word, or four `r8unorm` texels in each word from the low byte up, with the last word padded with zeros. A buffer of narrow elements packs its elements into words in the same way, four `u8` or two `u16` in each word. The codecs check `width` and `height`, then `format`, then `element` and `elements`, and then `split`, as the table lists them.

### Resource Parts

A version whose section would pass one frame travels as 2 to 32 RESOURCE parts. Each part holds the keys of the whole version and the key `split`. The parts go in order on one connection, and each part holds whole elements, without gap or overlap.

| `split` key | Type | Meaning |
|---|---|---|
| `version` | integer | The sender's counter of versions in parts, from 0 to 2^53 − 1 |
| `parts` | integer | The number of parts, 2 to 32 (`CALIPER_NET_RESOURCE_MAX_PARTS`) |
| `part` | integer | This part's number, from 0 to `parts` − 1 |
| `first` | integer (uint32) | The first element of the version that this part holds, 0 in part 0 |

The section of a part holds B bytes, more than 0 and a multiple of `stride`. The codecs check the keys of `split` in the order of the table. Then they check the byte limit before multiplication. A buffer holds at most 134,217,728 bytes, and a texture holds at most 268,435,456 bytes. The `count` must fit that limit divided by `stride`. The `first` index lies below `count`, and B divided by `stride` is at most `count` less `first`. Thus no product or sum of two values from the network can wrap.

A receiver puts the parts together with `SplitResources` in Python and TypeScript and `wire::SplitResources` in C++. Part 0 allocates `count` times `stride` bytes, which the check above bounds, and each part copies its elements in. The last part gives the whole version, which the receiver then treats as a version in one frame. Thus a viewer shows a version whole or not at all. These rules hold for each connection:

- A part whose version the receiver does not hold is dropped and counted. This is a part whose part 0 never came or was discarded.
- A part out of order, a part whose keys differ from those of part 0, and a last part that does not end at `count` are refused, and the receiver discards the version.
- Part 0 of a newer version of the same resource, or a version in one frame, discards an incomplete version.
- The receiver holds at most 2 incomplete versions (`CALIPER_NET_MAX_INCOMPLETE_UPDATES`), thus at most 512 MiB for two full textures. A third one discards the oldest.
- An incomplete version expires when 256 further RESOURCE frames (`CALIPER_NET_RESOURCE_PART_WAIT`) come on the connection before its next part.

A sender sends the parts of one version in order. Between two parts of a version, it sends fewer than 256 other RESOURCE frames. `resource_parts` in Python cuts a version into parts without a copy. The script cuts a version of more than 8 MiB into parts of 8 MiB. The hub keeps the frames of the parts until the version is whole, and then forwards and keeps them as one version.

### Resource Flow

A producer keeps at most one unsent RESOURCE for each resource of each program and connection, and a newer version replaces it, as with snapshots. A viewer that falls behind thus gets the newest version of each resource and loses the older ones. The script sends the frames of a pass in chunks of at most 8 MiB and 64 KiB. It sends the first chunk with the pass, and the other chunks at the next steps, each while the viewer's queue stays within that bound. A viewer takes no other pass until the chunks of a pass went. A hub forwards RESOURCE to each attached viewer that announced `resources`, with the same rule for each viewer, and it never sends one to another viewer. It forwards the parts of a version in parts only when the version is whole. It sends them to a viewer in order, one at a time, with at most one version in one frame between two parts, and a newer version of the same resource waits until they went. It forwards a viewer's PROGRAM to the producer as before, with its permission rules, and answers an instance with ERROR `unsupported` when the producer did not announce `resources`. It forwards a producer's PROGRAM to each attached viewer that announced `resources`. For a viewer that attaches later, the hub keeps each program's last draw half and the newest version of each of its resources, and sends them to that viewer after its WELCOME. A PROGRAM `remove`, or the draw half of another piece, drops what the hub keeps of the program. The same piece relayed again keeps its resources, thus a static resource, which the script publishes once, stays. The kept versions count toward the hub's budget of retained bytes, and a version over the budget is forwarded but not kept.

| Constant | Value | Meaning |
|---|---|---|
| `CALIPER_NET_MAX_RESOURCES` | 8 | Resources of one program |
| `CALIPER_NET_RESOURCE_MAX_BYTES` | 67,043,328 | Bytes of the section `resource`: 64 MiB less 64 KiB, thus a version fits one frame with its metadata |
| `CALIPER_NET_RESOURCE_VERSION_MAX_BYTES` | 134,217,728 | Bytes of a buffer version in parts: 128 MiB, the largest storage binding of the default limits of WebGPU |
| `CALIPER_NET_RESOURCE_TEXTURE_VERSION_MAX_BYTES` | 268,435,456 | Bytes of a texture version in parts, for 8,192 by 8,192 four-byte texels |
| `CALIPER_NET_RESOURCE_MAX_PARTS` | 32 | Parts of one resource version |
| `CALIPER_NET_RESOURCE_PART_WAIT` | 256 | RESOURCE frames after which an incomplete version expires |
| `CALIPER_NET_RESOURCE_STRIDE_MAX` | 256 | The largest `stride` |
| `CALIPER_NET_RESOURCE_SIDE_MAX` | 8,192 | The largest `width` and `height` of a texture, the default largest 2-D texture of WebGPU |
| `CALIPER_NET_PIECE_NAME_MAX` | 32 | Bytes of a piece's name |
| `CALIPER_NET_PIECE_VERSION_MAX` | 1,000,000 | The largest version of a piece |
| `CALIPER_NET_PIECE_COMMON_MAX` | 589,824 | Bytes of the section `common`: eight lib modules and `common.wgsl` of 64 KiB each |
| `CALIPER_NET_PIECE_SEGMENTS_MAX` | 16 | Items of `segments` |

## Control Extensions

The capabilities below extend `CONTROLS`, `CONTROL`, and `CONTROL_REPLY`. They use the existing message type IDs in `include/caliper/live_net.h`.

- **`text_params` (`CALIPER_NET_CAP_TEXT_PARAMS`):** Adds parameter type `text` (`CALIPER_NET_PARAM_TEXT`). Free-text parameter values hold valid UTF-8 without NUL characters and at most `CALIPER_NET_PARAM_TEXT_MAX` (4,096) bytes. Codecs enforce the same rules on both outbound and inbound `set` frames (`src/host/net/wire_controls.cpp`, `python/caliper/_wire_controls.py`, and `web/src/protocol/param-text.ts`).
- **`interpretation` (`CALIPER_NET_CAP_INTERPRETATION`):** Adds `CONTROL` op `interpret` (`CALIPER_NET_OP_INTERPRET`). Both peers must announce `interpretation`. Requests carry `interpretation = {"version": 1, "method": ..., "params": ...}`. The producer queues work for a step boundary, replies `queued` at once, and later sends one deferred `CONTROL_REPLY` with the original `request_id` and status `ok` (with a structured `result` object) or `error`.
- **`finished_runs` (`CALIPER_NET_CAP_FINISHED_RUNS`):** Adds run state `finished` to CONTROLS. A producer or hub sends `paused` to a peer without this capability. The wire minor version does not change.
- **`eval_full_occlude` (`CALIPER_NET_CAP_EVAL_FULL_OCCLUDE`):** Adds occlusion to an instrument-owned full `run.eval` reply. The viewer and producer both announce this capability with `controls` and `interpretation`. The producer must have a sender and active model service that support the request.

A direct producer includes the capability in WELCOME and SESSIONS when the viewer announces it in HELLO with both prerequisites.
An upstream producer includes it in HELLO and checks the hub's WELCOME.
Through a hub, the viewer checks the hub's WELCOME and the selected live producer's SESSIONS entry.
The hub checks both peers before it forwards the request.
Each negotiation applies to one connection. A new connection can negotiate support after the model service starts.
A producer refuses a full occlusion request if support is absent from the negotiation or the active model service.

On a connection with `eval_full_occlude`, the producer and the hub identify a failed full occlusion CONTROL by its metadata.
The op is `interpret` and the method is `run.eval`. The parameters have `reply = "full"` and an `expand` object with an `occlude` member.
For this decode error, the producer or hub sends ERROR with `in_reply_to` set to CONTROL and the valid nonzero `request_id`.
If the request ID is absent or invalid, the producer or hub closes that connection.
A hub uses the producer's request ID to complete the corresponding full occlusion request with the viewer's original ID.

A full occlusion request has `key`, `eval_id`, `reply = "full"`, and one input of shape `[1, C, H, W]`.
Its `expand` object has one `occlude` member with `size`, `stride`, and `fill`.
The optional `tag` uses the existing range of 0 through 16,777,215. `parent_eval_id` and affine expansion require a scores reply.
The existing row and element limits apply. The request uses the existing CONTROL, input payload and wire minor version.

The model service evaluates the original image and the occlusion batch at one checkpoint. Both passes use the same model weights.
It puts the `occlusion` table in the same instrument evaluation frame as the full result.
The first row gives the scores for the original image. The other rows follow the square origins in row order.
Each row has the tag, the evaluated step and the class log probabilities. The step is `-1` when it is absent.

| Constant | Value | Meaning |
|---|---|---|
| `CALIPER_NET_PARAM_TEXT_MAX` | 4,096 | UTF-8 bytes of a free-text parameter value |
| `CALIPER_NET_INTERPRET_MAX_BYTES` | 262,144 | Serialized JSON byte limit for an `interpretation` request or `result` object |
| `CALIPER_NET_INTERPRET_STRING_MAX` | 4,096 | UTF-8 bytes of any string inside an `interpretation` payload |

## Audio Views

The capability `audio` (`CALIPER_NET_CAP_AUDIO`) adds live view kind `9` (`CALIPER_NET_KIND_AUDIO`) for float32 PCM audio clips. Audio stays off by default across producers, hubs, and viewers unless `CALIPER_AUDIO=1` activates it. Live audio frames keep wire minor version `1` (`CALIPER_NET_PROTOCOL_MINOR`) and add no new message type IDs. Instead, audio clips travel through the `VIEWS` (`0x0020`) and `SNAPSHOT` (`0x0030`) messages.

A producer announces `audio` in `HELLO` or `WELCOME` only when audio activation is on. A viewer announces `audio` in `HELLO` only when it supports audio reception. The producer and the hub list kind `9` entries in `VIEWS` only for peers that announced `audio`. If a peer without `audio` sends `SUBSCRIBE` for an audio view, the server answers with `ERROR` or `VIEW_REPLY` code `unknown_view`.

### Audio Views Metadata

Each `VIEWS` entry of kind `9` carries the clip sample rate, one float32 sample source, and an empty default data view. The source uses frames-first layout with two named dimensions, `frame` and `channel`. Valid sample rates lie between `8,000` Hz and `192,000` Hz as a JSON integer, never a boolean. Valid channel counts are `1` for mono and `2` for stereo. The frame count `F` is at least `1`. The byte count `F * C * 4` stays within `CALIPER_NET_RESOURCE_MAX_BYTES`.

Audio views send full PCM data without reduction. Thus, `default` is the empty object `{}` or absent, and `SUBSCRIBE` or `VIEW_REQUEST` accepts only absent or empty `data_view`. Any non-empty `data_view` fails with `bad_data_view`. All subscribed audio viewers share one upstream subscription on a hub and receive bit-exact PCM data.

| Key | Type | Rule |
|---|---|---|
| `kind` | integer | `9` (`CALIPER_NET_KIND_AUDIO`) |
| `sample_rate` | integer | Required integer in `8,000` to `192,000` Hz |
| `sources` | array | One object: `{"name": "samples", "dtype": "f32", "dims": [{"name": "frame", "size": F}, {"name": "channel", "size": C}]}` |
| `default` | object | Empty object `{}` (non-empty `data_view` returns `bad_data_view`) |

### Audio Snapshot Payload

Each audio `SNAPSHOT` frame uses kind `9`, an empty `data_view`, a required integer `sample_rate`, and a raw `f32` section `data`. Section `data` stores little-endian interleaved frames-first samples with shape `[F, C]` and exact byte length `F * C * 4`. A decoder checks `sample_rate`, `Encoding.RAW`, dtype `f32`, rank `2`, frame and channel bounds, and the byte budget. It answers any violation with `bad_request`.

A sender may include optional `stats` with three finite floats `[min, max, rms]` for peak and root-mean-square level display. If `stats` is present and non-empty, a decoder requires exactly three finite numbers and refuses null or non-finite entries. When both peers negotiate `timelines`, the snapshot also carries section `stamp` with `RAW` dtype `i64` and shape `[2]` for `[step, wall_ns]`.

| Field or Section | Type | Rule |
|---|---|---|
| `sample_rate` | integer | Required integer in `8,000` to `192,000` Hz |
| `data_view` | object | Empty object `{}` |
| `stats` | array, optional | Three finite floats `[min, max, rms]` when present |
| Section `data` | RAW `f32`, `[F, C]` | Little-endian interleaved PCM, `F >= 1`, `C` in `{1, 2}`, byte length `F * C * 4 <= 67,043,328` |
| Section `stamp` | RAW `i64`, `[2]`, optional | `[step, wall_ns]` when peers negotiate `timelines` |

### Audio Limits

The four audio constants below live in the 3.2 draft block of `include/caliper/live_net.h`. Mono clips hold up to `16,760,832` frames, and stereo clips hold up to `8,380,416` frames. Both bounds keep the raw section within `CALIPER_NET_RESOURCE_MAX_BYTES` (`67,043,328` bytes), which leaves `64` KiB for frame headers and metadata.

| Constant | Value | Meaning |
|---|---|---|
| `CALIPER_NET_AUDIO_MIN_RATE_HZ` | 8,000 | Minimum valid `sample_rate` in Hz |
| `CALIPER_NET_AUDIO_MAX_RATE_HZ` | 192,000 | Maximum valid `sample_rate` in Hz |
| `CALIPER_NET_AUDIO_MAX_CHANNELS` | 2 | Largest supported channel count (mono or stereo) |
| `CALIPER_NET_AUDIO_MAX_FRAMES` | 16,760,832 | Largest mono frame count within `CALIPER_NET_RESOURCE_MAX_BYTES` |

## Wire Colormaps

The Caliper Net wire protocol supports 16 shared colormaps (`0` through `15`), generated from `scripts/shared_colors.json` and listed in `include/caliper/live_net.h` ([Wire Colormaps](wire-protocol.md#wire-colormaps)). Indices `0` through `7` are `viridis`, `magma`, `rdbu`, `greys`, `cividis`, `inferno`, `plasma`, and `turbo`. Indices `8` through `15` are `twilight`, `coolwarm`, `batlow`, `vik`, `roma`, `oslo`, `lajolla`, and `berlin`.

## Golden Frames

`tests/fixtures/wire_v3/v3_2` holds the frames of a 3.2 sender, with minor 2 in their header, which `gen_v3_2.py` writes for `generate.py`: HELLO and WELCOME with `scenes`, VIEWS with scenes and a starting camera, VIEWS with a scene whose keys are null (which mean the same as absent keys, so the scene takes the defaults), the resolved default scene data view, SCENE_UPDATE of each part and form, with and without stamps, the five pieces of a split update, SCENE_TRANSFORMS with one stamp, a stamp each and none, SCENE_CLEAR with and without `reset`, SCENE_CLASSES, VIEWS with timelines and recorded data views, SESSIONS with a recording, SNAPSHOT with a stamp, static, empty, of a bar chart, and of an audio clip (`audio_snapshot`), SERIES with a stamp per value (the draft's example frame), one stamp and decimated, CONTROLS with a stamp, TEXT, every recording message and CURSOR op, PROGRAM `set` of each output and `remove`, PROGRAM `set` of an instance of a piece with both halves and as a draw half alone, PROGRAM_STATE as an answer and on its own and of an instance, RESOURCE of a buffer, a struct buffer, a texture and an empty counted buffer, a texture of each other format (`resource_texture_r8`, `resource_texture_r32` and `resource_texture_wide`, an `r8unorm` texture 8,192 texels wide), a buffer of narrow elements (`resource_narrow_u8` and `resource_narrow_u16`), the three parts of a version in parts (`resource_split_0` to `_2`), and three parts that are valid frames but that a receiver drops or refuses in a sequence (`resource_split_orphan`, `resource_split_short` and `resource_split_differs`), a points update in the piece form (`scene_update_points_piece`) with the RESOURCE of its scene program (`resource_scene_points`), CONTROL `intervene` of each form, its CONTROL_REPLY, and CONTROLS with `interventions`. Each implementation decodes every frame to what its `.json` says and encodes it back to the same bytes, except `scene_update_points_future`, which carries a section no part has. `v3_2/invalid` holds frames every implementation refuses; its `expect.json` gives, for each, the reason and close code of a frame that is not well formed or the ERROR code of an invalid message.

This is `v3_2/scene_update_mesh.bin`: the surface of two triangles over four vertices, colored by their values through viridis on the fixed range −4 to 2.

```text
0000  43 41 4c 57 03 00 02 00 70 00 00 00 c8 01 00 00
0010  48 01 00 00 03 00 00 00 30 00 00 00 18 00 00 00
0020  10 00 00 00 7b 22 63 6f 6c 6f 72 6d 61 70 22 3a
0030  30 2c 22 66 6c 61 67 73 22 3a 30 2c 22 70 61 72
0040  74 22 3a 22 6d 65 73 68 22 2c 22 70 61 74 68 22
0050  3a 22 73 75 72 66 61 63 65 22 2c 22 73 65 63 74
0060  69 6f 6e 73 22 3a 5b 7b 22 64 74 79 70 65 22 3a
0070  30 2c 22 6e 61 6d 65 22 3a 22 70 6f 73 69 74 69
0080  6f 6e 73 22 2c 22 73 68 61 70 65 22 3a 5b 34 2c
0090  33 5d 7d 2c 7b 22 64 74 79 70 65 22 3a 34 2c 22
00a0  6e 61 6d 65 22 3a 22 69 6e 64 69 63 65 73 22 2c
00b0  22 73 68 61 70 65 22 3a 5b 32 2c 33 5d 7d 2c 7b
00c0  22 64 74 79 70 65 22 3a 30 2c 22 6e 61 6d 65 22
00d0  3a 22 76 61 6c 75 65 73 22 2c 22 73 68 61 70 65
00e0  22 3a 5b 34 5d 7d 5d 2c 22 73 65 71 22 3a 33 39
00f0  2c 22 73 74 61 6d 70 5f 6e 73 22 3a 38 31 32 33
0100  34 35 36 37 38 39 33 36 32 33 2c 22 73 74 61 74
0110  73 22 3a 5b 2d 31 2e 35 2c 31 2e 30 2c 2d 31 2e
0120  30 2c 31 2e 30 2c 2d 31 2e 30 2c 31 2e 30 2c 2d
0130  30 2e 37 35 2c 30 2e 35 5d 2c 22 73 75 62 22 3a
0140  32 2c 22 76 69 65 77 22 3a 22 6c 61 6e 64 73 63
0150  61 70 65 22 2c 22 76 6d 61 78 22 3a 32 2e 30 2c
0160  22 76 6d 69 6e 22 3a 2d 34 2e 30 7d 00 00 00 00
0170  00 00 80 bf 00 00 80 bf 00 00 40 bf 00 00 80 3f
0180  00 00 80 bf 00 00 80 be 00 00 80 bf 00 00 80 3f
0190  00 00 00 3e 00 00 80 3f 00 00 80 3f 00 00 00 3f
01a0  00 00 00 00 01 00 00 00 02 00 00 00 01 00 00 00
01b0  03 00 00 00 02 00 00 00 00 00 c0 bf 00 00 00 bf
01c0  00 00 80 3e 00 00 80 3f
```

| Offset | Bytes | Field | Value |
|---|---|---|---|
| 0 | `43 41 4c 57` | `magic` | `CALW` |
| 4 | `03 00`, `02 00` | `major`, `minor` | 3, 2 |
| 8 | `70 00` | `type` | `0x0070`, scene_update |
| 12 | `c8 01 00 00` | `frame_len` | 456 |
| 16 | `48 01 00 00` | `meta_len` | 328 |
| 20 | `03 00` | `section_count` | 3 |
| 24 | `30 00 00 00`, `18 00 00 00`, `10 00 00 00` | `section_len` | 48 `positions`, 24 `indices`, 16 `values` |
| 36 | `7b 22` to `30 7d` | metadata | 328 bytes, ending at offset 364, then 4 bytes of padding |
| 368 | `00 00 80 bf` … | `positions` f32 (4, 3) | (−1, −1, −0.75), (1, −1, −0.25), (−1, 1, 0.125), (1, 1, 0.5) |
| 416 | `00 00 00 00` … | `indices` i32 (2, 3) | (0, 1, 2), (1, 3, 2) |
| 440 | `00 00 c0 bf` … | `values` f32 (4,) | −1.5, −0.5, 0.25, 1 |

The metadata, in canonical form:

```json
{"colormap":0,"flags":0,"part":"mesh","path":"surface","sections":[{"dtype":0,"name":"positions","shape":[4,3]},{"dtype":4,"name":"indices","shape":[2,3]},{"dtype":0,"name":"values","shape":[4]}],"seq":39,"stamp_ns":81234567893623,"stats":[-1.5,1.0,-1.0,1.0,-1.0,1.0,-0.75,0.5],"sub":2,"view":"landscape","vmax":2.0,"vmin":-4.0}
```
