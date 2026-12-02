"""Encode the actual Hindi application capture without changing any results."""
from pathlib import Path
import json
import shutil
import subprocess

from build_application_demo import ass_time, digest, read, save

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/demos/20261128-hindi"
SID = "7ff91c01d01f442d824e366de3299348"


def main():
    capture = read(OUT / "recording_manifest.json")
    session = read(ROOT / "data/sessions" / SID / "session.json")
    result = read(ROOT / "data/sessions" / SID / "result.json")
    source = OUT / "Existing_Hindi_Recording.wav"
    assert session["language"] == result["language"] == "hi"
    assert session["status"] == result["status"] == "completed_with_warnings"
    assert [w["code"] for w in result["warnings"]] == ["cross_language_pilot"]
    assert all(v == "completed" for v in result["stage_status"].values())
    assert result["duration_samples"] == 220554 and result["sample_rate"] == 16000
    assert digest(source) == session["upload_sha256"]

    from abi.reporting import result_with_transcript_rows, session_csv, session_html
    exports = OUT / "Example_outputs"
    exports.mkdir(exist_ok=True)
    downloads = Path("/Users/hetparmar/Downloads")
    csv_path, json_path = downloads / (SID + ".csv"), downloads / (SID + ".json")
    assert csv_path.read_text() == session_csv(session, result).replace("\r\n", "\n")
    downloaded = read(json_path)
    assert downloaded["analysis"] == result_with_transcript_rows(result)
    assert downloaded["session"]["id"] == SID
    shutil.copy2(csv_path, exports / "Hindi_results.csv")
    shutil.copy2(json_path, exports / "Hindi_results.json")
    (exports / "Hindi_report.html").write_text(session_html(session, result))
    for name in ("timeline.svg", "timeline.png", "acoustics.svg", "acoustics.png"):
        shutil.copy2(ROOT / "artifacts/sessions" / SID / name, exports / name)

    captions = {
        0: ("Select Hindi for the existing recording", "Hindi selection guides transcription. The current emotion head was trained on English speech."),
        1: ("Upload existing Hindi audio and analyse", "Actual local application. Processing wait shortened; measured analysis took 36.09 seconds."),
        2: ("Five analysis stages completed", "Emotion mismatch: source label neutral; application predicts angry. This is a cross-language demonstration."),
        3: ("Hindi playback with frequency spectrum and timeline", "Original 13.8-second recording. The expression indicator is a model estimate, not verified emotion truth."),
        4: ("Hindi transcript and acoustic measurements", "Inspect the unedited ASR transcript, speaker measurements, pitch and recording-relative energy."),
        5: ("Download CSV JSON and the saved report", "Both browser downloads were checked against the saved Hindi session results."),
        6: ("Saved report with timeline and acoustic figures", "The report retains the cross-language warning and the original model outputs."),
        7: ("Hindi demonstration saved for review", "One detected voice. Source neutral versus predicted angry is retained as an observed limitation."),
    }
    lines, chapters, total, last_path, audio_offset = ["ffconcat version 1.0"], [], 0.0, None, None
    for segment in capture["segments"]:
        sid = segment["id"]
        stop = (segment["ended"] - segment["started"]) / 1000
        frames = [f for f in capture["frames"] if f["segment"] == sid]
        begin = total
        for i, frame in enumerate(frames):
            start = frame["seconds"]
            end = frames[i + 1]["seconds"] if i + 1 < len(frames) else stop
            speed = 3 if sid == 1 and start >= 3.5 else 1
            duration = max(0.001, (end - start) / speed)
            if i == 0:
                duration += start / speed
            last_path = OUT / "frames_live" / frame["file"]
            assert last_path.exists()
            lines += [f"file '{last_path}'", f"duration {duration:.6f}"]
            total += duration
        title, caption = captions[sid]
        chapters.append({"source_segment": sid, "title": title, "caption": caption,
                         "start_seconds": begin, "end_seconds": total,
                         "source_frames": len(frames), "processing_speedup": 3 if sid == 1 else 1})
        if sid == 3:
            times = [e["seconds"] for e in segment["events"] if e["name"].startswith("Audio playback")]
            audio_offset = begin + sum(times) / len(times)
    assert audio_offset is not None
    sync_path = OUT / "playback_sync.json"
    if sync_path.exists():
        sync = read(sync_path)
        audio_offset = sync["audio_offset_seconds"]
        assert all(abs(x["video_seconds"] - x["displayed_audio_seconds"] - audio_offset) <= 0.25
                   for x in sync["observations"])
    lines.append(f"file '{last_path}'")
    (OUT / "video_frames.ffconcat").write_text("\n".join(lines) + "\n")
    save(OUT / "Chapters.json", {"duration_seconds": total, "chapters": chapters,
                                "audio_offset_seconds": audio_offset, "audio_source": source.name})
    ass = ["[Script Info]", "ScriptType: v4.00+", "PlayResX: 1920", "PlayResY: 1080", "WrapStyle: 2", "",
           "[V4+ Styles]", "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
           "Style: Header,Arial,24,&H00FFFFFF,&H00FFFFFF,&H00000000,&H00000000,1,0,0,0,100,100,0,0,1,0,0,7,24,24,9,1",
           "Style: Footer,Arial,20,&H00714B2A,&H00714B2A,&H00FFFFFF,&H00FFFFFF,0,0,0,0,100,100,0,0,1,0,0,1,24,24,10,1", "", "[Events]",
           "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text"]
    metadata = [";FFMETADATA1", "title=VoxNadi Hindi Application Demo",
                "comment=Actual Safari capture using existing Hindi Rasa audio. Processing wait shortened. Original audio aligned during playback. English-trained emotion head; source-label mismatch preserved."]
    for number, chapter in enumerate(chapters, 1):
        begin, end = ass_time(chapter["start_seconds"]), ass_time(chapter["end_seconds"])
        ass.append(f"Dialogue: 0,{begin},{end},Header,,0,0,0,,VOXNADI  |  {number:02}  {chapter['title']}")
        ass.append(f"Dialogue: 0,{begin},{end},Footer,,0,0,0,,{chapter['caption']}")
        metadata += ["[CHAPTER]", "TIMEBASE=1/1000", f"START={round(chapter['start_seconds']*1000)}", f"END={round(chapter['end_seconds']*1000)}", "title=" + chapter["title"]]
    (OUT / "captions.ass").write_text("\n".join(ass) + "\n")
    (OUT / "chapters.ffmeta").write_text("\n".join(metadata) + "\n")
    graph = (f"[0:v]crop=2940:1518:0:180,scale=1920:992:flags=lanczos,pad=1920:1080:0:44:color=white,"
             f"drawbox=x=0:y=0:w=iw:h=44:color=0x153D73:t=fill,ass=filename={OUT / 'captions.ass'}[video];"
             f"[1:a]aresample=48000,adelay={round(audio_offset*1000)}:all=1,apad[audio]")
    video = OUT / "VoxNadi_Hindi_Application_Demo.mp4"
    command = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "warning", "-threads", "2", "-filter_complex_threads", "1",
               "-safe", "0", "-f", "concat", "-i", str(OUT / "video_frames.ffconcat"), "-i", str(source),
               "-i", str(OUT / "chapters.ffmeta"), "-filter_complex", graph,
               "-map", "[video]", "-map", "[audio]", "-map_metadata", "2", "-map_chapters", "2",
               "-t", f"{total:.6f}", "-r", "30", "-fps_mode", "cfr", "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
               "-threads", "4", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart", str(video)]
    save(OUT / "encoding_command.json", command)
    with (OUT / "encoding.log").open("w") as log:
        subprocess.run(command, check=True, stdout=log, stderr=log)
    (OUT / "Demo_Readme.txt").write_text(
        "VoxNadi Hindi application demonstration\nRecorded 28 November 2026 in Safari.\n\n"
        "Actual upload, fresh five-stage analysis, playback, frequency spectrum, timeline, Hindi transcript, speaker/acoustic measurements, "
        "CSV/JSON download and saved report are recorded. Source audio is an existing 13.784625-second Rasa Hindi human reading, "
        "selected deterministically before inference. Source provenance and original partition are retained in Audio_Provenance.json. "
        "This training-partition clip is used only for an application demonstration, not independent evaluation.\n\n"
        "The application retains its English-trained emotion head; Hindi selection guides transcription. All stages completed, with "
        "the expected cross_language_pilot warning. Source label neutral differs from the application's angry estimate throughout "
        "the covered speech. The mismatch and unedited ASR output are preserved. No accuracy is inferred from this single clip. "
        "New offline language-specific candidates still need continuous-conversation qualification before integration.\n\n"
        "Edited screen recording from actual window capture frames. Browser chrome, file dialogs and idle gaps are omitted. "
        "The processing wait is visibly shortened; measured processing remains 36.09 seconds. Original source audio accompanies "
        "only its recorded playback and is checked against the displayed playhead. No new microphone take or synthetic voice was made.\n"
    )
    print(json.dumps({"video": str(video), "duration_seconds": total, "audio_offset_seconds": audio_offset,
                      "chapters": len(chapters), "source_frames": len(capture["frames"])}, indent=2))


if __name__ == "__main__":
    main()
