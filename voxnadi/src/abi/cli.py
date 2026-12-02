from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path
from .common import config,location,read_json,write_json


def main():
    parser=argparse.ArgumentParser(description='Audio Behaviour Intelligence research workflow')
    sub=parser.add_subparsers(dest='command',required=True)
    for name in ('init','pilot-init','audit','select','evaluate','thesis','status','verify','train-all'): sub.add_parser(name)
    acquire=sub.add_parser('acquire'); acquire.add_argument('dataset',choices=['cremad','ravdess','all'],default='all',nargs='?')
    features=sub.add_parser('features');features.add_argument('kind',choices=['mfcc','wavlm','all']);features.add_argument('--heldout',action='store_true')
    train=sub.add_parser('train');train.add_argument('kind',choices=['mfcc','wavlm']);train.add_argument('--seed',type=int,default=42);train.add_argument('--resume',action='store_true')
    models=sub.add_parser('models');models.add_argument('--only',choices=['wavlm','asr','native','diarization','all'],default='all')
    analyse=sub.add_parser('analyse');analyse.add_argument('path',type=Path);analyse.add_argument('--language',choices=['en','hi','gu'],default='en');analyse.add_argument('--output',type=Path,default=location('artifacts/analysis.json'));analyse.add_argument('--no-transcription',action='store_true');analyse.add_argument('--model-profile',choices=['language-updated-v1','stable','language-preview-v1'],default='language-updated-v1')
    serve=sub.add_parser('serve');serve.add_argument('--port',type=int,default=8000)
    pilot=sub.add_parser('pilot-evaluate');pilot.add_argument('slot_id')
    args=parser.parse_args()
    try:
        if args.command=='init':
            from .checkpoints import initialise
            from .pilot import initialise as pilot_init
            value={'checkpoints':initialise(),'pilot':pilot_init()}
        elif args.command=='pilot-init':
            from .pilot import initialise
            value=initialise()
        elif args.command=='acquire':
            from .datasets import acquire_cremad,acquire_ravdess
            value={}
            if args.dataset in {'cremad','all'}:value['cremad']=acquire_cremad()
            if args.dataset in {'ravdess','all'}:value['ravdess']=acquire_ravdess()
        elif args.command=='audit':
            from .datasets import audit
            value=audit()
        elif args.command=='features':
            from .features import prepare
            value={k:prepare(k,args.heldout) for k in (['mfcc','wavlm'] if args.kind=='all' else [args.kind])}
        elif args.command in {'train','train-all'}:
            from .training import train,select_model
            if args.command=='train':value=train(args.kind,args.seed,args.resume)
            else:
                for kind in ('mfcc','wavlm'):
                    for seed in config()['training']['seeds']:train(kind,seed,resume=True)
                value=select_model()
        elif args.command=='models':
            from . import model_assets
            value={k:getattr(model_assets,'prepare_'+k)() for k in (['wavlm','asr','native','diarization'] if args.only=='all' else [args.only])}
        elif args.command=='select':
            from .training import select_model
            value=select_model()
        elif args.command=='evaluate':
            from .evaluation import sealed_evaluation
            value=sealed_evaluation()
        elif args.command=='analyse':
            from .pipeline import analyse
            value=analyse(args.path.resolve(),args.language,canonical_path=args.output.with_suffix('.wav'),run_asr=not args.no_transcription,model_profile=args.model_profile)
            write_json(args.output,value)
        elif args.command=='pilot-evaluate':
            from .scoring import evaluate_pilot
            value=evaluate_pilot(args.slot_id)
        elif args.command=='thesis':
            from .reporting import thesis_package
            value={'path':str(thesis_package())}
        elif args.command=='status':
            from .checkpoints import state
            value=state()
        elif args.command=='verify':
            from .verification import verify
            value=verify()
        elif args.command=='serve':
            import uvicorn
            uvicorn.run('abi.api:app',host='127.0.0.1',port=args.port);return
        print(json.dumps(value,indent=2,ensure_ascii=False))
    except (ValueError,FileNotFoundError,RuntimeError) as exc:
        print(f'Error: {exc}',file=sys.stderr);sys.exit(1)


if __name__=='__main__':main()
