# Week16 SnapKV 점수 계산. 마지막 prefill이 64개보다 짧아지는 경우를 방지한다.
WINDOW=64
def check(ok,msg):
    if not ok:raise ValueError(msg)
def snap_scores(ids,model):
    N=len(ids)
    import torch
    from transformers import AutoModelForCausalLM, DynamicCache
    from qk import project_q, accumulate
    check(torch.backends.mps.is_available(),'Apple Silicon MPS가 필요합니다.')
    cfg=model.config
    check((cfg.num_hidden_layers,cfg.num_attention_heads,cfg.num_key_value_heads)==(28,28,4),'Qwen 구성 오류')
    cache=DynamicCache(config=cfg)
    scores={}
    def hook(module,args,kwargs,out):
        i=module.layer_idx
        hidden=kwargs['hidden_states'] if 'hidden_states' in kwargs else args[0]
        q=project_q(module,hidden,kwargs['position_embeddings'])
        keys=cache.layers[i].keys
        check(q.shape[2]>=WINDOW and keys.shape[2]==N and i not in scores,'마지막 64개 Query 확인 실패')
        acc=torch.zeros((1,28,N),device='mps',dtype=torch.float32)
        # Only the last 64 queries. V2 applies causal masking before softmax.
        accumulate(q[:,:,-WINDOW:,:],keys,acc,N-WINDOW,16)
        acc=acc.cpu()
        check(torch.isfinite(acc).all().item() and (acc.sum(-1)-WINDOW).abs().max().item()<0.01,'비정상 attention')
        hist=acc[:,:,:-WINDOW]/WINDOW
        scores[i]=torch.nn.functional.avg_pool1d(hist,5,stride=1,padding=2).reshape(1,4,7,N-WINDOW).mean(2)
    x=torch.tensor([ids],device='mps')
    handles=[]
    try:
        with torch.inference_mode():
            # 마지막 호출에 관측 Query 64개가 모두 들어가도록 경계를 고정한다.
            ends=list(range(128,N,128))
            if N-ends[-1]<64:ends[-1]=N-64
            s=0
            for e in ends+[N]:
                if e==N:
                    handles=[l.self_attn.register_forward_hook(hook,with_kwargs=True) for l in model.model.layers]
                model(input_ids=x[:,s:e],past_key_values=cache,use_cache=True,logits_to_keep=1,
                      output_attentions=False,cache_position=torch.arange(s,e,device='mps'),
                      attention_mask=torch.ones((1,e),device='mps',dtype=torch.long))
                torch.mps.synchronize()
                torch.mps.empty_cache()
                if e%2048==0 or e==N:print('Prefill',e,'/',N,flush=True)
                s=e
    finally:
        for h in handles:h.remove()
    check(set(scores)==set(range(28)),'레이어 누락')
    return scores

