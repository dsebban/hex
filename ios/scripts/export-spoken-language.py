"""Whisper tiny's language step as one Core ML model: 10 s of 16 kHz audio in, he-minus-en logit out."""
import sys,json,re,numpy as np,torch,torch.nn as nn,coremltools as ct
from transformers import WhisperForConditionalGeneration as W, WhisperFeatureExtractor as F, WhisperTokenizer as T
N=160000
name='openai/whisper-tiny'
m=W.from_pretrained(name,attn_implementation='eager').eval();fe=F.from_pretrained(name);t=T.from_pretrained(name)
sot,he,en=[t.convert_tokens_to_ids(x) for x in('<|startoftranscript|>','<|he|>','<|en|>')]
class LID(nn.Module):
    def __init__(s):
        super().__init__()
        k=torch.arange(400).float();w=torch.hann_window(400);f=torch.arange(201).float()[:,None]
        a=2*np.pi*f*k/400
        s.register_buffer('kern',torch.cat([torch.cos(a)*w,-torch.sin(a)*w])[:,None])
        s.register_buffer('mel',torch.tensor(np.asarray(fe.mel_filters).T,dtype=torch.float32)[None])
        e=m.model.encoder;s.c1,s.c2,s.layers,s.norm=e.conv1,e.conv2,e.layers,e.layer_norm
        s.register_buffer('pos',e.embed_positions.weight[:N//320][None].detach().clone())
        d=m.model.decoder
        s.register_buffer('tok',(d.embed_tokens.weight[sot]+d.embed_positions.weight[0])[None,None].detach().clone())
        s.dl,s.dn=d.layers,d.layer_norm
        s.register_buffer('dir',(d.embed_tokens.weight[he]-d.embed_tokens.weight[en]).detach().clone())
    def logmel(s,x):
        x=nn.functional.pad(x[:,None],(200,200),mode='reflect')
        y=nn.functional.conv1d(x,s.kern,stride=160)[:,:,:N//160]
        p=y[:,:201]**2+y[:,201:]**2
        l=torch.log(torch.clamp(torch.matmul(s.mel,p),min=1e-10))*0.4342944819
        l=torch.maximum(l,l.amax(dim=(1,2),keepdim=True)-8.0)
        return (l+4.0)/4.0
    def forward(s,x):
        g=nn.functional.gelu
        h=g(s.c2(g(s.c1(s.logmel(x))))).transpose(1,2)+s.pos
        for l in s.layers:h=l(h,None,None)[0]
        h=s.norm(h);q=s.tok
        for l in s.dl:q=l(q,encoder_hidden_states=h,use_cache=False)[0]
        return (s.dn(q)[:,0]*s.dir).sum(-1)
lid=LID().eval()
if __name__=='__main__':
    x=torch.randn(1,N)*.05
    with torch.no_grad():
        a=lid.logmel(x);b=fe(x[0].numpy(),sampling_rate=16000,return_tensors='pt',padding='do_not_pad').input_features
        print('mel diff',float((a-b).abs().max()))
        tr=torch.jit.trace(lid,x)
    full={'kern','mel'}
    seen={'front':True}
    def sel(op):  # float32 until the log-mel is scaled: fp16 loses quiet frames
        if not seen['front']:return True
        if op.op_type=='conv' and op.strides is not None and list(op.strides.val)==[1] and op.x.shape[1]==80: seen['front']=False;return True
        return False
    ml=ct.convert(tr,inputs=[ct.TensorType(name='audio',shape=(1,N),dtype=np.float32)],outputs=[ct.TensorType(name='hebrew_minus_english',dtype=np.float32)],minimum_deployment_target=ct.target.iOS18,compute_precision=ct.transform.FP16ComputePrecision(op_selector=sel),compute_units=ct.ComputeUnit.CPU_AND_NE)
    ml.short_description='Hebrew or English, from OpenAI Whisper tiny (MIT)'
    ml.save('SpokenLanguage-fp16.mlpackage')
    import coremltools.optimize.coreml as o
    q=o.linear_quantize_weights(ml,o.OptimizationConfig(global_config=o.OpLinearQuantizerConfig(mode='linear_symmetric',weight_threshold=4096)))
    q.save('SpokenLanguage.mlpackage')
