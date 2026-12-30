"""The default never loads the main engine: transcribe() with every helper replaced by a stub and Nemotron made to fail, in fourteen situations (needs the trained files; no model runs, 2 s)."""
import json, sys, tempfile
from unittest import mock
from pathlib import Path
import numpy as np, soundfile as sf
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from mixscribe import cli, bodhan, tracks
class Loaded(Exception): pass
def big(*a,**k): raise Loaded
cli.small.there=lambda repo: True; cli.Nemotron=big; cli.second_engines=big; cli.Helper=mock.MagicMock(); cli.bodhan.tracks_reader=lambda codes,names=(): mock.Mock(codes=codes)
W=[{"text":w,"start":1+i*.5,"end":1.4+i*.5,"support":1} for i,w in enumerate("मैं कल report भेज दूँगा".split())]; ENG=[{**w,"text":x} for w,x in zip(W,"i will send the report".split())]
said=lambda words: lambda wav,indic,windows=(),helper=None: [dict(w) for w in words]
def no(*a,**k): raise RuntimeError("could not run")
cli.language_shares=lambda *a: {"hi":.9}; cli.sounds.heard=lambda *a: []; cli.feelings.judged=lambda *a: []; cli.voices.apart=lambda *a: []; cli.speakers.diarize=lambda wav: {"stride":.01,"probs":PROBS,"talk_seconds":{0:5}}
two=lambda t: lambda wav,codes,cache,runs=None,apart=None: {"words":[dict(w) for w in t],"second":[],"apart":[],"trained":bodhan.trained_files(codes),"failed":{}}
def run(name,flags,track=None,native=W,own=None,talk=True):
    global PROBS; PROBS=np.zeros((1200,2)); PROBS[100:900,0]=.99 if talk else 0
    cli.native_opinion=said(native) if native is not None else no; cli.bodhan.tracks_read=track or no; cli.bodhan.words=two(own) if own else no
    with tempfile.TemporaryDirectory() as d:
        f=Path(d)/"a.wav"; sf.write(f,(np.random.default_rng(0).normal(0,.05,12*16000)*np.r_[np.zeros(16000),np.ones(8*16000),np.zeros(3*16000)]).astype("float32"),16000); sys.argv=["mixscribe",str(f),*flags]
        try: cli.main(); r="finished, "+str(json.loads((Path(d)/"a.mixscribe/transcript.json").read_text())["receipt"]["words"])+" words"
        except Loaded: r="LOADED THE MAIN ENGINE"
        except SystemExit as e: r=f"ended: {str(e)[:90]}"
    out.append((name,r))
out=[]; T=lambda wav,reader,ended=None: {"texts":["मैं कल report भेज दूँगा"]*99,"languages":["hi"]*99,"trained":bodhan.trained_files(reader.codes),"failed":{}}
run("own tracks",[],T); run("English talk",[],T,ENG); run("Bodhan cannot read tracks",[],None,W,W); run("Bodhan fails, English talk",[],None,ENG,ENG); run("only SraVaani runs",[]); run("only Bodhan runs",[],None,None,W); run("nothing runs",[],None,None); run("no speakers",["--no-speakers"],T,W,W); run("nobody found",[],T,W,W,False)
run("--languages english",["--languages","english"],T,ENG,ENG); run("--full",["--full"],T,W,W); run("--full, English",["--full","--languages","english"],T,ENG,ENG); run("--quick",["--quick"],T,W,W); run("--languages tamil",["--languages","tamil,english"],T,W,W)
print(); [print(f"{n:28} {r}") for n,r in out]
WANT={"--full","--full, English","--languages tamil"}; wrong=[n for n,r in out if (r=="LOADED THE MAIN ENGINE")!=(n in WANT)]; sys.exit(f"WRONG: {wrong}" if wrong else 0)
