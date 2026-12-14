# Move definitions (labelling guide)

Everyone labels with these definitions, so the labels are consistent. Times are in seconds from the start of the video. If you're not sure about a segment, label it `unsure` rather than guessing; those rows are left out of training.

| Label | Starts when | Ends when |
|---|---|---|
| `en_garde` | fencer is settled in guard, feet still | any foot starts to move |
| `advance` | front foot lifts to step forward | back foot lands, guard re-established |
| `retreat` | back foot lifts to step backward | front foot lands, guard re-established |
| `lunge` | front foot lifts and the back leg drives forward | front foot lands and the body reaches its furthest point |
| `recovery` | after a lunge, the body starts moving back | guard re-established |
| `balestra` (optional) | both feet leave the ground in a forward jump | both feet land |
| `fleche` (not used: our footage is sabre, where it is not allowed) | back foot crosses in front of the front foot | fencer is running or stops |
| `unsure` | anything unclear | |

Rules:
- One row per action. Consecutive actions may touch (end of one = start of the next) but must not overlap.
- Gaps between labelled rows are treated as unlabelled, not as `en_garde`.
- `fencer` is the id shown on the overlay video (0 = left, 1 = right).
- `person` is the fencer's name (or any consistent id). The evaluation holds out one person at a time, so the same person must have the same name in every video.
- `video` is the file name without `.mp4`, exactly as in `outputs/`.
- Read times from the `overlay.mp4` made by the pipeline: the top-left corner shows the exact time and frame number. In VLC, pause and press `E` to step one frame at a time.
