# Perception demonstration recording

The demonstration comes from a development desktop recording dated October 26, 2026. Visible source logs identify the BEVFusion inference bridge. The selected interval is **02:36–03:24**, showing the highway approach, vehicles ahead, and the narrowing section. It is a qualitative running-stack example, not a benchmark of recognition accuracy or closed-loop success rate.

![Highway camera and BEV preview](highway_preview.gif)

## Edits

The 48 s MP4 retains 1× playback speed and has no audio. The original recording also has no audio stream. Four camera views are stacked above the original RViz BEV pane. Terminal windows, the window title bars, and the RViz sidebar containing account/path information are excluded. The retained camera and BEV outputs are not redrawn or augmented with generated boxes.

The 8 s GIF uses source **02:58–03:06**, at 6 fps and reduced resolution for a lightweight README preview. Its playback duration remains 8 s. [The larger still](highway_poster.jpg) is from source 03:02. Small detections and map lines are easier to inspect in the MP4 or still than in the GIF.

The MP4 is `media/highway_highlight.mp4` in the local preparation and is intentionally ignored by Git. A reviewed MP4 can later be hosted on YouTube or as a release attachment; no public video upload has been performed by the build script.

## Recreate the edit

With FFmpeg and ffprobe installed, supply the separately held 2560×1080 recording:

```bash
python3 tools/build_highway_demo.py /path/to/recording.mp4 --output /path/to/new-output-directory
```

The command refuses to overwrite existing media, checks the expected frame dimensions, and verifies that the source hash is unchanged. `LOCAL_highway_build.json` records source/output hashes, exact intervals, and crop coordinates. It stays local and is ignored by Git. The command does not run MORAI, ROS, or an inference server.
