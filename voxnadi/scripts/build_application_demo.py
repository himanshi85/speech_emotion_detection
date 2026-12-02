"""Encode real Safari application captures into a chaptered demonstration.

Source frames come from CUA window screenshots taken during actual UI actions.
No interface, prediction, graph or result is synthesised. Processing waits may
be shortened; original sample audio accompanies its recorded playback only.
"""
from pathlib import Path
import csv
import hashlib
import json
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/demos/20261128"
SID = "199b5a3bd866450a994b7228c6b05f9a"


def read(path):
    return json.loads(path.read_text())


def save(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def ass_time(seconds):
    hundredths = round(seconds * 100)
    return f"{hundredths // 360000}:{hundredths // 6000 % 60:02}:{hundredths // 100 % 60:02}.{hundredths % 100:02}"


def main():
    capture = read(OUT / "recording_manifest.json")
    session_dir = ROOT / "data/sessions" / SID
    session = read(session_dir / "session.json")
    result = read(session_dir / "result.json")
    assert session["status"] == result["status"] == "completed"
    assert len(result["warnings"]) == 0
    assert result["sample_rate"] == 16000 and result["duration_samples"] == 480000
    assert set(result["stage_status"]) == {"vad", "diarization", "emotion", "acoustics", "transcription"}
    source = OUT / "SBC006_existing_conversation_30s.wav"
    assert digest(source) == session["upload_sha256"]

    exports = OUT / "Example_outputs"
    exports.mkdir(exist_ok=True)
    from abi.reporting import result_with_transcript_rows, session_csv, session_html

    csv_download = Path("/Users/hetparmar/Downloads") / (SID + ".csv")
    json_download = Path("/Users/hetparmar/Downloads") / (SID + ".json")
    assert csv_download.read_text() == session_csv(session, result).replace("\r\n", "\n")
    downloaded = read(json_download)
    assert downloaded["session"]["id"] == SID
    assert downloaded["analysis"] == result_with_transcript_rows(result)
    shutil.copy2(csv_download, exports / "Conversation_results.csv")
    shutil.copy2(json_download, exports / "Conversation_results.json")
    (exports / "Conversation_report.html").write_text(session_html(session, result))
    for name in ("timeline.svg", "timeline.png", "acoustics.svg", "acoustics.png"):
        shutil.copy2(ROOT / "artifacts/sessions" / SID / name, exports / name)

    captions = {
        1: ("Language selection and microphone controls", "The demonstration uses an existing English conversation; no new microphone recording is made."),
        2: ("Upload existing audio and analyse", "Processing wait shortened. Measured analysis: 44.60 seconds for the 30-second recording."),
        3: ("Completed conversation analysis", "Speech, speakers, vocal expression, acoustic cues and transcription have completed."),
        4: ("Playback with synchronised frequency and timeline displays", "Original conversation audio plays here. Emotion labels are model estimates; pitch and loudness are measurements."),
        5: ("Speaker statistics transcript and acoustic charts", "Inspect speaking share, turns, transcript, pitch and relative loudness on the saved audio."),
        6: ("Export results as CSV", "The downloaded CSV was checked against the saved session results."),
        7: ("JSON export and readable session report", "Export structured results or open the generated conversation report."),
        8: ("Generated report and scientific figures", "The report includes measurements, speaker and emotion timelines, acoustic plots and the transcript."),
        9: ("Saved English benchmark curves and confusion matrix", "These are the application's saved prototype benchmarks; clip scores are separate from conversation accuracy."),
        10: ("Language-specific saved benchmark views", "Switch between English, Hindi and Gujarati benchmark views."),
        11: ("Saved Hindi evaluation", "Inspect the existing Hindi clip benchmark and its measured training curves."),
        12: ("Saved Gujarati evaluation", "Inspect the existing Gujarati clip benchmark; small emotion-class support limits interpretation."),
        13: ("Inspect saved model experiments", "Training curves, validation metrics and recording-linked predictions remain available in Research."),
        14: ("MFCC benchmark and saved-session reopening", "The analysed conversation remains saved for playback, review and export."),
    }
    frame_lines = ["ffconcat version 1.0"]
    chapters = []
    total = 0.0
    last_path = None
    audio_offset = None
    for segment in capture["segments"]:
        if segment.get("excluded"):
            continue
        sid = segment["id"]
        stop = (segment["ended"] - segment["started"]) / 1000
        if sid == 8:
            stop = min(stop, 8.0)  # Keep the visual report, before detailed JSON.
        records = [r for r in capture["frames"] if r["segment"] == sid and r["seconds"] < stop]
        assert records
        chapter_start = total
        for i, frame in enumerate(records):
            start = frame["seconds"]
            end = min(records[i + 1]["seconds"] if i + 1 < len(records) else stop, stop)
            speed = 3.0 if sid == 2 and start >= 3.847 else 1.0
            duration = max(0.001, (end - start) / speed)
            if i == 0:
                duration += start / speed
            path = OUT / "frames_live" / frame["file"]
            assert path.exists()
            frame_lines += [f"file '{path}'", f"duration {duration:.6f}"]
            last_path = path
            total += duration
        title, caption = captions[sid]
        chapters.append({"source_segment": sid, "title": title, "caption": caption,
                         "start_seconds": chapter_start, "end_seconds": total,
                         "processing_speedup": 3 if sid == 2 else 1,
                         "source_frames": len(records)})
        if sid == 4:
            requested, started = [e["seconds"] for e in segment["events"] if e["label"].startswith("Audio playback")]
            audio_offset = chapter_start + (requested + started) / 2
    assert audio_offset is not None
    sync_path = OUT / "playback_sync.json"
    if sync_path.exists():
        sync = read(sync_path)
        audio_offset = sync["audio_offset_seconds"]
        assert all(abs(x["video_seconds"] - x["displayed_audio_seconds"] - audio_offset) <= 0.25
                   for x in sync["observations"])
    frame_lines.append(f"file '{last_path}'")
    (OUT / "video_frames.ffconcat").write_text("\n".join(frame_lines) + "\n")
    save(OUT / "Chapters.json", {"duration_seconds": total, "chapters": chapters,
                                "audio_offset_seconds": audio_offset,
                                "audio_source": source.name,
                                "audio_alignment": "Identical source file aligned to displayed playback times; approximately 0.2 second precision." if sync_path.exists() else "Initial alignment to the recorded Play click; final displayed-playhead check required."})
    ass = ["[Script Info]", "ScriptType: v4.00+", "PlayResX: 1920", "PlayResY: 1080", "WrapStyle: 2", "",
           "[V4+ Styles]", "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
           "Style: Header,Arial,24,&H00FFFFFF,&H00FFFFFF,&H00000000,&H00000000,1,0,0,0,100,100,0,0,1,0,0,7,24,24,9,1",
           "Style: Footer,Arial,20,&H00714B2A,&H00714B2A,&H00FFFFFF,&H00FFFFFF,0,0,0,0,100,100,0,0,1,0,0,1,24,24,10,1", "", "[Events]",
           "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text"]
    metadata = [";FFMETADATA1", "title=VoxNadi Working Application Demo", "comment=Actual Safari application recording with existing public conversation audio. Processing wait shortened; original sample audio aligned during playback."]
    for number, chapter in enumerate(chapters, 1):
        begin, end = ass_time(chapter["start_seconds"]), ass_time(chapter["end_seconds"])
        ass.append(f"Dialogue: 0,{begin},{end},Header,,0,0,0,,VOXNADI  |  {number:02}  {chapter['title']}")
        ass.append(f"Dialogue: 0,{begin},{end},Footer,,0,0,0,,{chapter['caption']}")
        metadata += ["[CHAPTER]", "TIMEBASE=1/1000", f"START={round(chapter['start_seconds']*1000)}", f"END={round(chapter['end_seconds']*1000)}", "title=" + chapter["title"]]
    (OUT / "captions.ass").write_text("\n".join(ass) + "\n")
    (OUT / "chapters.ffmeta").write_text("\n".join(metadata) + "\n")
    filter_graph = (
        f"[0:v]crop=2940:1518:0:180,scale=1920:992:flags=lanczos,pad=1920:1080:0:44:color=white,"
        f"drawbox=x=0:y=0:w=iw:h=44:color=0x153D73:t=fill,"
        f"ass=filename={OUT / 'captions.ass'}[video];"
        f"[1:a]aresample=48000,adelay={round(audio_offset*1000)}:all=1,apad[audio]"
    )
    video = OUT / "VoxNadi_Working_Application_Demo.mp4"
    command = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "warning", "-threads", "2", "-filter_complex_threads", "1",
               "-safe", "0", "-f", "concat", "-i", str(OUT / "video_frames.ffconcat"), "-i", str(source),
               "-i", str(OUT / "chapters.ffmeta"), "-filter_complex", filter_graph,
               "-map", "[video]", "-map", "[audio]", "-map_metadata", "2", "-map_chapters", "2",
               "-t", f"{total:.6f}", "-r", "30", "-fps_mode", "cfr", "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
               "-threads", "4", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart", str(video)]
    save(OUT / "encoding_command.json", command)
    with (OUT / "encoding.log").open("w") as log:
        subprocess.run(command, check=True, stdout=log, stderr=log)
    (OUT / "Demo_Readme.txt").write_text(
        "VoxNadi working application demonstration\nRecorded 28 November 2026 in Safari.\n\n"
        "The video shows the actual local application using an existing 30-second English SBC006 public-corpus excerpt. "
        "A new upload and analysis completed all five stages without warnings. Playback, frequency display, timelines, transcript, "
        "speaker statistics, acoustic charts, CSV/JSON downloads, the generated report, saved benchmark views and experiment selection are shown.\n\n"
        "This is an edited screen recording made from actual application-window capture frames. Browser chrome, file-dialog navigation "
        "and idle gaps are omitted. The analysis wait is shortened and labelled; the measured processing time remains 44.60 seconds. "
        "The original source waveform is aligned to the recorded playback action. There is no new microphone take or synthetic voice.\n\n"
        "The benchmark and experiment screens reflect the deployed prototype and its saved studies. They are not the expanded "
        "seven-family thesis comparison. The prototype retains its established English WavLM emotion head; the language selector configures "
        "transcription. The new language-specific candidates still require continuous-conversation qualification before application integration.\n\n"
        "Vocal-expression labels are predictions, not independent emotion truth. The 80.8% value is speech coverage, not accuracy. "
        "Showing microphone controls does not claim a fresh microphone test.\n\n"
        "Audio source: Santa Barbara Corpus of Spoken American English, SBC006, University of California Santa Barbara.\n"
        "https://www.linguistics.ucsb.edu/research/santa-barbara-corpus-spoken-american-english\n"
        "The local excerpt and its provenance were retained from the earlier project demonstration.\n"
    )
    print(json.dumps({"video": str(video), "duration_seconds": total,
                      "audio_offset_seconds": audio_offset, "chapters": len(chapters),
                      "source_frames": sum(c["source_frames"] for c in chapters)}, indent=2))


if __name__ == "__main__":
    main()
