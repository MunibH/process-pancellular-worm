### vertically concatenate mp4s

-ss start time
-t duration

ffmpeg -ss 00:00:29 -t 00:00:10 -i registered_elastix_overlay.mp4 -ss 00:00:29 -t 00:00:10 -i registered_finetuned_overlay.mp4 `
-filter_complex "[0:v][1:v] vstack=inputs=2,fps=15,scale=480:-1:flags=lanczos,split [a][b];[a] palettegen [p];[b][p] paletteuse" `
output.gif