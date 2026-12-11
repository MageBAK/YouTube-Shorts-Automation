#!/usr/bin/env python3
"""Step 05: final audio review for generated voiceover and subtitles."""
from __future__ import annotations
import argparse,difflib,json,os,re,shutil,subprocess,sys,tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parent
CFG=ROOT/"Step_05_Audio_Review.json"
SCRIPT=ROOT/"Step_03_Script_Generation.json"
SUBS=ROOT/"Step_04_Subtitle_Builder.json"
AUDIO=ROOT/"Step_05_Voiceover_Generator.mp3"
SRT=ROOT/"Step_05_Voiceover_Generator.srt"
WORD=re.compile(r"[a-z0-9]+(?:['’][a-z0-9]+)?",re.I)
TIME=re.compile(r"^(\d{2}):(\d{2}):(\d{2}),(\d{3}) --> (\d{2}):(\d{2}):(\d{2}),(\d{3})$")

def load(path):
    if not path.is_file(): raise FileNotFoundError(f"Required input missing: {path.name}")
    return json.loads(path.read_text(encoding="utf-8"))

def words(text): return [m.group().lower().replace("’","'") for m in WORD.finditer(text)]

def wer(ref,hyp):
    prev=list(range(len(hyp)+1))
    for i,a in enumerate(ref,1):
        cur=[i]+[0]*len(hyp)
        for j,b in enumerate(hyp,1):
            cur[j]=min(prev[j-1]+(a!=b),prev[j]+1,cur[j-1]+1)
        prev=cur
    return round(prev[-1]/max(1,len(ref)),4)

def inputs():
    script=load(SCRIPT); rows=load(SUBS)
    if not isinstance(script,list) or len(script)<7 or any(not isinstance(x,str) or not x.strip() for x in script):
        raise ValueError("Step 03 must contain hook, at least five scenes, and ending.")
    if not isinstance(rows,list) or not rows: raise ValueError("Step 04 must remain an ordered [scene_id, text] array.")
    texts=[]
    for n,row in enumerate(rows,1):
        if not isinstance(row,list) or len(row)!=2 or not all(isinstance(x,str) and x.strip() for x in row):
            raise ValueError(f"Invalid Step 04 row {n}.")
        texts.append(row[1].strip())
    return " ".join(x.strip() for x in script)," ".join(texts),len(rows)

def seconds(m,k=0):
    h,mi,s,ms=(int(m.group(k+i)) for i in range(1,5))
    return h*3600+mi*60+s+ms/1000

def parse_srt(duration):
    raw=SRT.read_text(encoding="utf-8-sig").strip()
    if not raw: raise ValueError("Step 05 SRT is empty.")
    cues=[]; prior=0.0
    for n,entry in enumerate(re.split(r"\r?\n\s*\r?\n",raw),1):
        lines=entry.splitlines()
        if len(lines)<3 or lines[0].strip()!=str(n): raise ValueError(f"Invalid SRT structure at cue {n}.")
        m=TIME.match(lines[1].strip())
        if not m: raise ValueError(f"Invalid SRT timestamp at cue {n}.")
        start,end=seconds(m),seconds(m,4); caption=[x.strip() for x in lines[2:] if x.strip()]
        if not caption or len(caption)>2 or end<=start or start<prior-0.01 or end>duration+0.05:
            raise ValueError(f"Invalid SRT text or timing at cue {n}.")
        text=" ".join(caption); cues.append({"index":n,"start":start,"end":end,"tokens":words(text)})
        prior=end
    return cues

def probe():
    p=subprocess.run(["ffprobe","-v","error","-show_streams","-show_format","-of","json",str(AUDIO)],check=True,capture_output=True,text=True)
    data=json.loads(p.stdout); streams=[x for x in data.get("streams",[]) if x.get("codec_type")=="audio"]
    if not streams: raise ValueError("MP3 has no audio stream.")
    duration=float(data.get("format",{}).get("duration") or streams[0].get("duration") or 0)
    if duration<=0 or streams[0].get("codec_name")!="mp3": raise ValueError("MP3 codec or duration is invalid.")
    return {"duration_seconds":round(duration,3),"codec":streams[0]["codec_name"],"sample_rate":streams[0].get("sample_rate"),"channels":streams[0].get("channels"),"size_bytes":AUDIO.stat().st_size}

def audio_checks(cfg):
    warnings=[]
    p=subprocess.run(["ffmpeg","-hide_banner","-i",str(AUDIO),"-af",f"silencedetect=noise={cfg['silence_noise_db']}dB:d={cfg['silence_min_duration_seconds']}","-f","null","-"],capture_output=True,text=True)
    if p.returncode: raise RuntimeError("FFmpeg silence analysis failed: "+p.stderr[-1500:])
    starts=re.findall(r"silence_start:\s*([0-9.]+)",p.stderr)
    ends=re.findall(r"silence_end:\s*([0-9.]+)\s*\|\s*silence_duration:\s*([0-9.]+)",p.stderr)
    silences=[{"start":float(a),"end":float(b),"duration":float(d)} for a,(b,d) in zip(starts,ends) if float(d)>=cfg["long_silence_warning_seconds"]]
    if silences: warnings.append(f"{len(silences)} silence interval(s) exceed {cfg['long_silence_warning_seconds']} seconds.")
    v=subprocess.run(["ffmpeg","-hide_banner","-i",str(AUDIO),"-af","volumedetect","-f","null","-"],capture_output=True,text=True)
    if v.returncode: raise RuntimeError("FFmpeg volume analysis failed: "+v.stderr[-1500:])
    a=re.search(r"mean_volume:\s*(-?[\d.]+)\s*dB",v.stderr); b=re.search(r"max_volume:\s*(-?[\d.]+)\s*dB",v.stderr)
    mean=float(a.group(1)) if a else None; peak=float(b.group(1)) if b else None
    if peak is not None and peak>=cfg["clip_peak_warning_dbfs"]: warnings.append(f"Peak level near clipping: {peak:.1f} dBFS.")
    if mean is not None and mean<cfg["low_mean_warning_dbfs"]: warnings.append(f"Average audio level is low: {mean:.1f} dBFS.")
    return warnings,{"long_silences":silences,"mean_volume_dbfs":mean,"peak_volume_dbfs":peak}

def runtime(torch):
    if torch.cuda.is_available(): return "cuda:0",torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return "cpu",torch.float32

def gemma_phase(work):
    """Listen to the generated MP3 with Gemma 4 E4B-it through llama.cpp GGUF."""
    binary = shutil.which("llama-mtmd-cli")
    model_path = os.environ.get("STEP05_GEMMA_MODEL_FILE", "").strip()
    mmproj_path = os.environ.get("STEP05_GEMMA_MMPROJ_FILE", "").strip()
    if not binary or not model_path or not Path(model_path).is_file():
        raise RuntimeError("llama-mtmd-cli or Gemma 4 E4B-it GGUF model is missing.")
    if not mmproj_path or not Path(mmproj_path).is_file():
        raise RuntimeError("Gemma 4 E4B-it multimodal projector is missing.")
    script, step04, _ = inputs()
    prompt = (
        "Listen to the attached voiceover audio. Evaluate intelligibility, pronunciation, "
        "naturalness, pacing, emotional delivery, abrupt cuts, and audible artifacts. "
        "Compare spoken content with the reference script and subtitles. Be conservative. "
        "Return ONLY JSON with numeric scores from 1 to 5 for intelligibility, pronunciation, "
        "naturalness, pacing, emotional_fit, cutoff_and_artifacts, overall_score; also include "
        "critical_issues and observations arrays. No markdown. "
        "REFERENCE SCRIPT: " + script + " REFERENCE SUBTITLES: " + step04
    )
    plan_path = os.environ.get("STEP05_EXPRESSION_PLAN_FILE", "").strip()
    if plan_path and Path(plan_path).is_file():
        plan = json.loads(Path(plan_path).read_text(encoding="utf-8"))
        target = {
            "selected_speaker": plan.get("speaker"),
            "speaker_reason": plan.get("speaker_reason"),
            "voice_profile": plan.get("voice_profile"),
            "scene_directions": plan.get("scenes", {}),
        }
        prompt += (
            " PRE-GENERATION VOICE DIRECTION TO VERIFY: "
            + json.dumps(target, ensure_ascii=False)
            + " Judge emotional_fit against these intended directions, while allowing natural "
            "variation and preserving intelligibility. Confirm the selected speaker remains "
            "consistent throughout the recording."
        )
    command = [
        binary, "-m", model_path, "--mmproj", mmproj_path, "--ctx-size", "8192",
        "--threads", str(max(2, min(os.cpu_count() or 2, 8))), "-ngl", "0",
        "--no-mmproj-offload", "--temp", "0.1", "--top-p", "0.8", "--top-k", "40",
        "-n", "512", "--audio", str(AUDIO), "--prompt", prompt,
    ]
    result = subprocess.run(command, check=True, capture_output=True, text=True, timeout=2400)
    output = result.stdout or ""
    parsed = None
    decoder = json.JSONDecoder()
    for match in re.finditer(r"\{", output):
        try:
            candidate, _ = decoder.raw_decode(output[match.start():])
        except json.JSONDecodeError:
            continue
        if isinstance(candidate, dict) and "overall_score" in candidate:
            parsed = candidate
            break
    if parsed is None:
        raise RuntimeError("Gemma 4 E4B-it did not return valid review JSON. " + output[-2500:] + (result.stderr or "")[-1000:])
    score = float(parsed.get("overall_score", 0))
    review_cfg = load(CFG)
    min_score = float(review_cfg.get("gemma_min_score", 3.5))
    fail_score = float(review_cfg.get("gemma_fail_score", 2.5))
    if not 1 <= fail_score < min_score <= 5:
        raise RuntimeError("Gemma score thresholds in Step_05_Audio_Review.json are invalid.")
    if not 1 <= score <= 5:
        raise RuntimeError("Gemma 4 E4B-it overall_score must be between 1 and 5.")
    for key in ("intelligibility", "pronunciation", "naturalness", "pacing", "emotional_fit", "cutoff_and_artifacts"):
        value = float(parsed.get(key, 0))
        if not 1 <= value <= 5:
            raise RuntimeError(f"Gemma 4 E4B-it {key} score must be between 1 and 5.")
        parsed[key] = round(value, 2)
    parsed["overall_score"] = round(score, 2)
    parsed["critical_issues"] = [str(x).strip() for x in parsed.get("critical_issues", []) if str(x).strip()]
    parsed["observations"] = [str(x).strip() for x in parsed.get("observations", []) if str(x).strip()]
    parsed["verdict"] = "failed" if score < fail_score else ("needs_review" if score < min_score else "passed")
    (work / "gemma.json").write_text(json.dumps(parsed, ensure_ascii=False), encoding="utf-8")


def asr_phase(work):
    import torch
    from qwen_asr import Qwen3ASRModel
    model=None
    try:
        cfg=load(CFG); device,dtype=runtime(torch)
        model=Qwen3ASRModel.from_pretrained(cfg["models"]["asr"],dtype=dtype,device_map=device,max_inference_batch_size=1,max_new_tokens=2048)
        result=model.transcribe(audio=str(AUDIO),language="English")[0]; text=str(result.text or "").strip()
        if not text: raise RuntimeError("Qwen3-ASR returned an empty transcript.")
        (work/"asr.json").write_text(json.dumps({"language":result.language,"text":text},ensure_ascii=False),encoding="utf-8")
    finally:
        del model
        if torch.cuda.is_available(): torch.cuda.empty_cache()

def align_phase(work):
    import torch
    from qwen_asr import Qwen3ForcedAligner
    model=None
    try:
        cfg=load(CFG); transcript=load(work/"asr.json"); device,dtype=runtime(torch)
        model=Qwen3ForcedAligner.from_pretrained(cfg["models"]["forced_aligner"],dtype=dtype,device_map=device)
        result=model.align(audio=str(AUDIO),text=transcript["text"],language="English")[0]
        items=[{"text":str(x.text),"start":float(x.start_time),"end":float(x.end_time)} for x in result]
        if not items: raise RuntimeError("ForcedAligner returned no word timestamps.")
        (work/"alignment.json").write_text(json.dumps(items,ensure_ascii=False),encoding="utf-8")
    finally:
        del model
        if torch.cuda.is_available(): torch.cuda.empty_cache()

def timing_check(cues,items,cfg):
    aligned=[]
    for item in items:
        for token in words(item["text"]): aligned.append({"word":token,"start":item["start"],"end":item["end"]})
    expected=[w for cue in cues for w in cue["tokens"]]; actual=[x["word"] for x in aligned]
    matcher=difflib.SequenceMatcher(a=expected,b=actual,autojunk=False); mapping={}
    for block in matcher.get_matching_blocks():
        for j in range(block.size): mapping[block.a+j]=block.b+j
    cursor=checked=0; deviations=[]
    for cue in cues:
        n=len(cue["tokens"]); indexes=[mapping[i] for i in range(cursor,cursor+n) if i in mapping]; cursor+=n
        if not indexes or len(indexes)/max(1,n)<0.75: continue
        first,last=aligned[indexes[0]],aligned[indexes[-1]]
        ds=abs(cue["start"]-first["start"]); de=abs(cue["end"]-last["end"]); checked+=1
        if max(ds,de)>cfg["max_timing_delta_seconds"]: deviations.append({"cue":cue["index"],"start_delta":round(ds,3),"end_delta":round(de,3)})
    warnings=[]
    if checked==0: warnings.append("Subtitle cues could not be mapped confidently to aligned speech.")
    elif deviations: warnings.append(f"{len(deviations)} subtitle cue(s) exceed the {cfg['max_timing_delta_seconds']}s timing tolerance.")
    return warnings,{"aligned_words":len(aligned),"cues_checked":checked,"deviations":deviations}

def report(cfg,work):
    if not AUDIO.is_file() or AUDIO.stat().st_size<1024: raise FileNotFoundError("Step 05 MP3 missing or too small.")
    if not SRT.is_file() or SRT.stat().st_size<20: raise FileNotFoundError("Step 05 SRT missing or too small.")
    script,step04,count=inputs(); audio=probe(); cues=parse_srt(audio["duration_seconds"])
    gemma=load(work/"gemma.json"); asr=load(work/"asr.json"); alignment=load(work/"alignment.json")
    sw,tw,aw,cw=words(script),words(step04),words(asr["text"]),[x for c in cues for x in c["tokens"]]
    s4,ar,sr=wer(sw,tw),wer(sw,aw),wer(tw,cw); errors=[]; warnings=[]
    if gemma["verdict"]=="failed": errors.append(f"Gemma 4 E4B-it audio quality score {gemma['overall_score']:.1f}/5 is below the failure threshold.")
    elif gemma["verdict"]=="needs_review": warnings.append(f"Gemma 4 E4B-it audio quality score {gemma['overall_score']:.1f}/5 requires review.")
    if gemma["critical_issues"]: errors.extend("Gemma: "+item for item in gemma["critical_issues"])
    if s4>0.02: errors.append("Step 04 wording differs from Step 03 narration.")
    if sr>0.02: errors.append("Step 05 SRT wording differs from Step 04 subtitles.")
    if ar>cfg["max_asr_wer"]: errors.append(f"ASR WER {ar:.1%} exceeds {cfg['max_asr_wer']:.1%}.")
    elif ar>cfg["review_asr_wer"]: warnings.append(f"ASR WER {ar:.1%}; listen to confirm the narration.")
    awarn,ad=audio_checks(cfg); warnings+=awarn
    twarn,td=timing_check(cues,alignment,cfg); warnings+=twarn
    quality_score=float(gemma["overall_score"])*20.0-min(20.0,ar*20.0)-min(60.0,len(errors)*15.0)-min(20.0,len(warnings)*3.0)
    return {"status":"PASS" if not errors and gemma["verdict"]=="passed" else "FAIL", "score":round(max(0.0,min(100.0,quality_score)),2),
        "audio":{**audio,**ad},"gemma":gemma,"counts":{"script_words":len(sw),"subtitle_blocks":count,"srt_cues":len(cues)},
        "wer":{"step03_vs_step04":s4,"step03_vs_asr":ar,"step04_vs_srt":sr},
        "timing":td,"errors":errors,"warnings":warnings,"transcript":asr["text"]}

def run_child(phase,work):
    p=subprocess.run([sys.executable,str(Path(__file__).resolve()),"--phase",phase,"--work-dir",str(work)],capture_output=True,text=True)
    if p.returncode: raise RuntimeError(f"{phase} model process failed:\n{(p.stdout+p.stderr)[-8000:]}")

def main():
    parser=argparse.ArgumentParser(description="Gemma 4 E4B-it audio, Qwen3 ASR, forced-alignment, and FFmpeg review.")
    parser.add_argument("--phase",choices=("all","gemma","asr","align"),default="all"); parser.add_argument("--work-dir",type=Path); parser.add_argument("--json-output",type=Path)
    args=parser.parse_args()
    if args.phase!="all":
        if args.work_dir is None: raise SystemExit("--work-dir required.")
        args.work_dir.mkdir(parents=True,exist_ok=True)
        gemma_phase(args.work_dir) if args.phase=="gemma" else (asr_phase(args.work_dir) if args.phase=="asr" else align_phase(args.work_dir)); return
    cfg=load(CFG)
    for tool in ("ffmpeg","ffprobe"):
        if not shutil.which(tool): raise RuntimeError(f"{tool} required.")
    with tempfile.TemporaryDirectory(prefix="step05_review_") as temp:
        work=Path(temp); run_child("gemma",work); run_child("asr",work); run_child("align",work); result=report(cfg,work)
    lines=["# Step 05 — Final Audio Review","",f"**Status:** {result['status']}","",
        f"- Audio: {result['audio']['duration_seconds']:.2f}s MP3",
        f"- Gemma audio score: {result['gemma']['overall_score']:.1f}/5 ({result['gemma']['verdict']})",
        f"- Script words: {result['counts']['script_words']}; SRT cues: {result['counts']['srt_cues']}",
        f"- ASR WER: {result['wer']['step03_vs_asr']:.1%}",
        f"- Timing cues checked: {result['timing']['cues_checked']}",""]
    if result["errors"]: lines+=["## Errors",*[f"- {x}" for x in result["errors"]],""]
    if result["warnings"]: lines+=["## Warnings",*[f"- {x}" for x in result["warnings"]],""]
    if not result["errors"] and not result["warnings"]: lines.append("All automated checks passed.")
    lines+=["","## ASR transcript","",result["transcript"],""]
    output="\n".join(lines); print(output)
    if args.json_output:
        args.json_output.parent.mkdir(parents=True, exist_ok=True)
        args.json_output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    summary=os.getenv("GITHUB_STEP_SUMMARY")
    if summary:
        with Path(summary).open("a",encoding="utf-8") as f: f.write(output+"\n")
    raise SystemExit(0)

if __name__=="__main__": main()
