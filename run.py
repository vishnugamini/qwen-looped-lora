"""Fine-tune Qwen3 with shared LoRA adapters and a repeated middle block."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import statistics
import time

import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = 'Qwen/Qwen3-0.6B'
REVISION = 'c1899de289a04d12100db370d81485cdf75e47ca'

class LoRALinear(nn.Module):
    """W x + scale B A x; frozen W and shared adapters at repeated depths."""
    def __init__(self, base, rank=8, scale=2.0):
        super().__init__()
        self.base = base
        self.scale = scale
        self.a = nn.Parameter(torch.empty(rank, base.in_features, device=base.weight.device))
        self.b = nn.Parameter(torch.zeros(base.out_features, rank, device=base.weight.device))
        nn.init.uniform_(self.a, -1/math.sqrt(base.in_features), 1/math.sqrt(base.in_features))

    def forward(self, x):
        update = F.linear(F.linear(x, self.a.to(x.dtype)), self.b.to(x.dtype))
        return self.base(x) + self.scale * update

def digest(items):
    h = hashlib.sha256()
    for name, t in items:
        h.update(name.encode())
        h.update(t.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes())
    return h.hexdigest()

def sync(device):
    if device.type == 'cuda': torch.cuda.synchronize()
    elif device.type == 'mps': torch.mps.synchronize()

def configure(model, loops):
    original = list(model.model.layers)
    if len(original) != 28:
        raise ValueError('Expected 28 original layers. Configure a fresh model only once.')
    if loops < 1:
        raise ValueError('Loop count must be positive.')
    # Register repeated references, not copies: both base weights and LoRA are shared.
    schedule = original[:10] + original[10:14]*loops + original[14:]
    model.model.layers = nn.ModuleList(schedule)
    model.config.num_hidden_layers = len(schedule)
    if hasattr(model.config, 'layer_types'):
        types = list(model.config.layer_types)
        model.config.layer_types = types[:10] + types[10:14]*loops + types[14:]
    model.config.use_cache = False
    return original

def adapters(original):
    for i, layer in enumerate(original):
        for name in ['q_proj','v_proj']:
            module = getattr(layer.self_attn, name)
            yield f'layers.{i}.{name}.a', module.a
            yield f'layers.{i}.{name}.b', module.b

def load_model(args, lora=True):
    device = torch.device(args.device)
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    if device.type=='cuda':
        torch.cuda.set_device(0)
        torch.cuda.set_per_process_memory_fraction(args.memory_fraction)
        torch.cuda.empty_cache()
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path, torch_dtype=torch.bfloat16 if device.type=='cuda' else torch.float32,
        attn_implementation='sdpa', local_files_only=True).to(device)
    tok = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    model.requires_grad_(False)
    if lora:
        for layer in model.model.layers:
            for name in ['q_proj','v_proj']:
                setattr(layer.self_attn, name, LoRALinear(getattr(layer.self_attn,name)))
    original = configure(model,args.loops)
    if getattr(args,'grad_checkpoint',False):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    return model,tok,original,device

def load_data(tok, directory, split):
    path=Path(directory)/f'{split}.jsonl'
    rows=[json.loads(x) for x in path.read_text().splitlines()]
    result=[]
    for index,row in enumerate(rows):
        context=row.get('context','')
        text=(context+'\n' if context else '')+'Question: '+row['question']+'\nAnswer:'
        p=tok.apply_chat_template([
            {'role':'system','content':'Answer the question with only the answer, without explanation.'},
            {'role':'user','content':text}],tokenize=True,return_dict=False,
            add_generation_prompt=True,enable_thinking=False)
        target=tok.encode(row['answer'],add_special_tokens=False)+[tok.eos_token_id]
        result.append({'index':index,'tokens':p+target[:-1],
            'positions':list(range(len(p)-1,len(p)+len(target)-1)),
            'targets':target,'prompt':p,'answer':row['answer']})
    return result

def collate(items,pad,device):
    # Round to 8 tokens for tensor-core-friendly shapes, without truncation.
    length=math.ceil(max(len(x['tokens']) for x in items)/8)*8
    n=max(len(x['targets']) for x in items)
    ids=torch.full((len(items),length),pad,dtype=torch.long)
    attention=torch.zeros_like(ids)
    positions=torch.zeros((len(items),n),dtype=torch.long)
    targets=torch.zeros_like(positions)
    mask=torch.zeros((len(items),n),dtype=torch.float32)
    for i,x in enumerate(items):
        size=len(x['tokens']);nt=len(x['targets'])
        ids[i,:size]=torch.tensor(x['tokens']);attention[i,:size]=1
        positions[i,:nt]=torch.tensor(x['positions'])
        targets[i,:nt]=torch.tensor(x['targets']);mask[i,:nt]=1
    return tuple(x.to(device) for x in [ids,attention,positions,targets,mask])

def compute_loss(model,batch):
    ids,attention,positions,targets,mask=batch
    h=model.model(input_ids=ids,attention_mask=attention,use_cache=False).last_hidden_state
    h=h.gather(1,positions.unsqueeze(-1).expand(-1,-1,h.size(-1)))
    logits=model.lm_head(h).float()
    ce=F.cross_entropy(logits.flatten(0,1),targets.flatten(),reduction='none').view_as(mask)
    return (ce*mask).sum()/mask.sum()

def plan_batches(data,batch_size,seed):
    # Length buckets reduce padding; every example appears once, in the same order in both runs.
    indices=list(range(len(data)));random.Random(seed).shuffle(indices)
    ordered=[]
    for start in range(0,len(indices),batch_size*32):
        ordered.extend(sorted(indices[start:start+batch_size*32],key=lambda i:len(data[i]['tokens'])))
    batches=[ordered[i:i+batch_size] for i in range(0,len(ordered),batch_size)]
    random.Random(seed+1).shuffle(batches)
    return batches

def save_adapters(original,path):
    torch.save({k:v.detach().cpu() for k,v in adapters(original)},path)

def verify(args):
    model,tok,original,device=load_model(args,lora=False)
    model.eval()
    x=torch.tensor([[10,20,30,40]],device=device)
    # Fresh unmodified model vs single-loop wrapper.
    configure(model,1)
    with torch.no_grad(): reference=model(x,use_cache=False).logits
    # Install zero-output adapters; results must remain identical.
    torch.manual_seed(args.seed)
    for layer in model.model.layers:
        for name in ['q_proj','v_proj']:
            setattr(layer.self_attn,name,LoRALinear(getattr(layer.self_attn,name)))
    original=list(model.model.layers)
    with torch.no_grad(): output=model(x,use_cache=False).logits
    delta=(output-reference).abs().max().item();assert delta==0,delta
    configure(model,2)
    assert model.model.layers[10] is model.model.layers[14]
    counts=[0]*28;hooks=[]
    for i,layer in enumerate(original):
        def hook(module,inputs,output,idx=i): counts[idx]+=1
        hooks.append(layer.register_forward_hook(hook))
    with torch.no_grad(): full=model(x,use_cache=False).logits
    for hook in hooks:hook.remove()
    assert counts==[2 if 10<=i<14 else 1 for i in range(28)],counts
    with torch.no_grad(): prefix=model(x[:,:2],use_cache=False).logits
    causal=(prefix-full[:,:2]).abs().max().item();assert causal<0.1,causal
    before=digest((n,p) for n,p in model.named_parameters() if not p.requires_grad)
    init=digest(adapters(original))
    assert {id(p) for p in model.parameters() if p.requires_grad}=={id(p) for _,p in adapters(original)}
    data=load_data(tok,args.data,'train')
    batch=collate(data[:2],tok.eos_token_id,device)
    model.train();opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=1e-4)
    loss=compute_loss(model,batch);loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for _,p in adapters(original))
    opt.step();opt.zero_grad(set_to_none=True)
    assert digest((n,p) for n,p in model.named_parameters() if not p.requires_grad)==before
    assert digest(adapters(original))!=init
    model.eval()
    with torch.no_grad(): expected=model(x,use_cache=False).logits
    path=Path(args.out)/'verified-adapters.pt';path.parent.mkdir(parents=True,exist_ok=True)
    save_adapters(original,path)
    saved=torch.load(path,weights_only=True)
    with torch.no_grad():
        for _,p in adapters(original):p.zero_()
        for name,p in adapters(original):p.copy_(saved[name].to(device))
        actual=model(x,use_cache=False).logits
    reload_delta=(actual-expected).abs().max().item();assert reload_delta==0
    result={'one_loop_zero_adapter_logit_difference':delta,'layer_calls':counts,
        'causal_prefix_difference':causal,'all_frozen_weights_unchanged':True,
        'adapter_weights_changed':True,'all_adapter_gradients_finite':True,
        'adapter_reload_logit_difference':reload_delta,'trainable_parameters':sum(p.numel() for _,p in adapters(original)),
        'loss':float(loss.detach()),'gpu':torch.cuda.get_device_name() if device.type=='cuda' else str(device)}
    (Path(args.out)/'verification.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)

def train(args):
    out=Path(args.out);out.mkdir(parents=True,exist_ok=False)
    model,tok,original,device=load_model(args)
    data=load_data(tok,args.data,'train')
    batches=plan_batches(data,args.batch_size,args.seed)
    initial=digest(adapters(original))
    config=vars(args)|{'checkpoint':MODEL,'revision':REVISION,'train_examples':len(data),
        'epoch_steps':len(batches),'original_layers':28,'layer_applications':len(model.model.layers),
        'loop_layers_1based':[11,12,13,14],'trainable_parameters':sum(p.numel() for _,p in adapters(original)),
        'lora':{'rank':8,'scale':2.0,'targets':['q_proj','v_proj'],'shared_between_loops':True},
        'adapter_initial_sha256':initial,'batch_order_sha256':hashlib.sha256(json.dumps(batches).encode()).hexdigest(),
        'data_sha256':hashlib.sha256((Path(args.data)/'train.jsonl').read_bytes()).hexdigest(),
        'torch':torch.__version__,'gpu':torch.cuda.get_device_name() if device.type=='cuda' else str(device),
        'training_loss':'answer tokens plus EOS only','kv_cache':False,'precision':str(next(model.parameters()).dtype)}
    (out/'config.json').write_text(json.dumps(config,indent=2));print(json.dumps(config),flush=True)
    opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=1e-4,weight_decay=0.0,
                          fused=device.type=='cuda')
    model.train()
    saved={k:p.detach().clone() for k,p in adapters(original)}
    # Warm kernels and allocator; then restore adapters and optimizer for actual timing.
    for _ in range(args.warmup):
        opt.zero_grad(set_to_none=True)
        l=compute_loss(model,collate([data[i] for i in batches[0]],tok.eos_token_id,device))
        l.backward();opt.step()
    sync(device)
    with torch.no_grad():
        for k,p in adapters(original):p.copy_(saved[k])
    del saved
    opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=1e-4,weight_decay=0.0,fused=device.type=='cuda')
    if args.mode=='bench':
        # Measure representative batches across all lengths, including the longest batch.
        order=sorted(range(len(batches)),key=lambda b:max(len(data[i]['tokens']) for i in batches[b]))
        chosen=[order[round(j*(len(order)-1)/max(1,args.steps-1))] for j in range(args.steps)]
        schedule=[batches[j] for j in chosen]
    else:schedule=batches
    records=[];sync(device)
    if device.type=='cuda':torch.cuda.reset_peak_memory_stats()
    started=time.perf_counter()
    with (out/'steps.jsonl').open('w') as log:
        for step,indices in enumerate(schedule,1):
            start=time.perf_counter()
            opt.zero_grad(set_to_none=True)
            b=collate([data[i] for i in indices],tok.eos_token_id,device)
            l=compute_loss(model,b);l.backward()
            norm=torch.nn.utils.clip_grad_norm_([p for _,p in adapters(original)],1.0,error_if_nonfinite=True)
            opt.step();sync(device)
            value=float(l.detach());assert math.isfinite(value)
            record={'step':step,'seconds':time.perf_counter()-start,'loss':value,
                'grad_norm':float(norm),'examples':len(indices),'padded_tokens':b[0].numel(),
                'max_tokens':b[0].shape[1]}
            records.append(record);log.write(json.dumps(record)+'\n');log.flush()
            if args.save_every and step % args.save_every == 0:
                save_adapters(original,out/'progress-adapters.pt')
                temporary=out/'checkpoint.tmp'
                torch.save({'step':step,'optimizer':opt.state_dict(),
                    'adapters':{k:p.detach().cpu() for k,p in adapters(original)},
                    'cpu_rng_state':torch.get_rng_state(),
                    'cuda_rng_state':torch.cuda.get_rng_state_all() if device.type=='cuda' else None},temporary)
                temporary.replace(out/'checkpoint-latest.pt')
            if step%10==0 or step==len(schedule):print(json.dumps(record),flush=True)
    sync(device);elapsed=time.perf_counter()-started
    result={'mode':args.mode,'loops':args.loops,'batch_size':args.batch_size,
        'steps':len(records),'examples':sum(r['examples'] for r in records),'epoch_steps':len(batches),
        'training_seconds':elapsed,'mean_step_seconds':statistics.mean(r['seconds'] for r in records),
        'projected_epoch_seconds':statistics.mean(r['seconds'] for r in records)*len(batches),
        'peak_allocated_gib':torch.cuda.max_memory_allocated()/2**30 if device.type=='cuda' else None,
        'peak_reserved_gib':torch.cuda.max_memory_reserved()/2**30 if device.type=='cuda' else None,
        'first_loss':records[0]['loss'],'last_loss':records[-1]['loss'],
        'unique_train_examples_seen':len({i for indices in schedule for i in indices})}
    save_adapters(original,out/'last-adapters.pt')
    (out/'result.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)

def evaluate(args):
    model,tok,original,device=load_model(args,lora=not args.no_lora)
    if args.adapter:
        saved=torch.load(args.adapter,map_location='cpu',weights_only=True)
        assert set(saved)=={k for k,_ in adapters(original)},'Adapter keys do not match.'
        with torch.no_grad():
            for name,p in adapters(original):p.copy_(saved[name].to(device))
    model.eval();data=load_data(tok,args.data,args.split)
    if args.limit:data=data[:args.limit]
    predictions=[];sync(device);start=time.perf_counter()
    with torch.inference_mode():
        for offset in range(0,len(data),args.batch_size):
            items=data[offset:offset+args.batch_size]
            sequences=[list(x['prompt']) for x in items]
            generated=[[] for _ in items];done=[False]*len(items)
            for _ in range(args.max_new_tokens):
                length=max(map(len,sequences))
                ids=torch.full((len(items),length),tok.eos_token_id,dtype=torch.long,device=device)
                mask=torch.zeros_like(ids)
                last=[]
                for i,seq in enumerate(sequences):
                    ids[i,:len(seq)]=torch.tensor(seq,device=device);mask[i,:len(seq)]=1;last.append(len(seq)-1)
                h=model.model(ids,attention_mask=mask,use_cache=False).last_hidden_state
                h=h[torch.arange(len(items),device=device),torch.tensor(last,device=device)]
                tokens=model.lm_head(h).argmax(-1).tolist()
                for i,token in enumerate(tokens):
                    if done[i]:continue
                    if token==tok.eos_token_id:done[i]=True
                    else:generated[i].append(token);sequences[i].append(token)
                if all(done):break
            for row,ids in zip(items,generated):
                text=tok.decode(ids,skip_special_tokens=True).strip()
                exact=text.lower()==row['answer'].lower()
                predictions.append({'index':row['index'],'prediction':text,'answer':row['answer'],
                    'exact_match':exact,'correct':exact})
            if (offset//args.batch_size+1)%10==0:
                print(json.dumps({'evaluated':len(predictions),'total':len(data)}),flush=True)
    sync(device)
    result={'split':args.split,'count':len(data),'loops':args.loops,'adapter':args.adapter,
        'accuracy':sum(x['correct'] for x in predictions)/len(predictions),
        'seconds':time.perf_counter()-start,'predictions':predictions,
        'accuracy_metric':'exact-match',
        'exact_match_accuracy':sum(x['exact_match'] for x in predictions)/len(predictions),
        'max_new_tokens':args.max_new_tokens,'lora_enabled':not args.no_lora,
        'checkpoint':MODEL,'revision':REVISION,
        'validation_data_sha256':hashlib.sha256((Path(args.data)/f'{args.split}.jsonl').read_bytes()).hexdigest()}
    Path(args.out).write_text(json.dumps(result,indent=2))
    print(json.dumps({k:v for k,v in result.items() if k!='predictions'}),flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=['verify','bench','epoch','eval'],required=True)
    p.add_argument('--loops',type=int,choices=[1,2,3,4,5,6,7,8,9,10,100],default=1)
    p.add_argument('--model-path',default='model');p.add_argument('--data',default='data')
    p.add_argument('--out',required=True);p.add_argument('--batch-size',type=int,default=8)
    p.add_argument('--steps',type=int,default=20);p.add_argument('--warmup',type=int,default=2)
    p.add_argument('--seed',type=int,default=42);p.add_argument('--memory-fraction',type=float,default=.45)
    p.add_argument('--device',default='cuda')
    p.add_argument('--adapter');p.add_argument('--split',choices=['valid','test'],default='valid')
    p.add_argument('--limit',type=int,default=0)
    p.add_argument('--grad-checkpoint',action='store_true')
    p.add_argument('--save-every',type=int,default=0)
    p.add_argument('--max-new-tokens',type=int,default=8)
    p.add_argument('--no-lora',action='store_true',help='Evaluate original weights without adding adapters.')
    args=p.parse_args()
    if args.batch_size < 1 or args.steps < 1 or args.warmup < 0 or args.max_new_tokens < 1:
        p.error('Batch size, steps and token budget must be positive; warmup must be nonnegative.')
    if args.mode == 'verify' and args.loops != 1:
        p.error('Verification starts from --loops 1 and checks two loops internally.')
    if args.mode == 'eval':
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    if args.no_lora and (args.mode!='eval' or args.adapter):
        p.error('--no-lora requires eval mode without --adapter')
    if args.mode=='verify':verify(args)
    elif args.mode=='eval':evaluate(args)
    else:train(args)

if __name__=='__main__':main()
