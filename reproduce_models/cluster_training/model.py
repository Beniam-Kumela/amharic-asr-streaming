"""Jiang-inspired encoder masks for Transformers 4.51.3 Wav2Vec2BertForCTC."""
import math, json
from pathlib import Path
import torch
from torch import nn


def count(m):
    return sum(p.numel() for p in m.parameters())


def layers(m):
    return m.wav2vec2_bert.encoder.layers


def base_model(path):
    from transformers import AutoModelForCTC
    m = AutoModelForCTC.from_pretrained(path, torch_dtype=torch.float32)
    assert m.config.model_type == 'wav2vec2-bert'
    return m


def linear_slice(m, rows=None, cols=None):
    w = m.weight.detach()
    if rows is not None:
        w = w.index_select(0, torch.as_tensor(rows, device=w.device))
    if cols is not None:
        w = w.index_select(1, torch.as_tensor(cols, device=w.device))
    n = nn.Linear(w.shape[1], w.shape[0], bias=m.bias is not None, device=w.device, dtype=w.dtype)
    with torch.no_grad():
        n.weight.copy_(w)
        if m.bias is not None:
            b = m.bias.detach()
            if rows is not None:
                b = b.index_select(0, torch.as_tensor(rows, device=b.device))
            n.bias.copy_(b)
    return n


class ZeroConv(nn.Module):
    def forward(self, hidden_states, attention_mask=None):
        return torch.zeros_like(hidden_states)


def compact(m, plan):
    assert len(plan['layers']) == len(layers(m))
    for l, spec in zip(layers(m), plan['layers']):
        for name in ('ffn1', 'ffn2'):
            f = getattr(l, name)
            ix = spec[name]
            assert ix and len(set(ix)) == len(ix)
            f.intermediate_dense = linear_slice(f.intermediate_dense, rows=ix)
            f.output_dense = linear_slice(f.output_dense, cols=ix)
        a = l.self_attn
        hs = a.head_size
        heads = spec['heads']
        assert heads and len(set(heads)) == len(heads)
        assert a.position_embeddings_type in (None, 'relative', 'relative_key'), a.position_embeddings_type
        ix = [h*hs+j for h in heads for j in range(hs)]
        for name in ('linear_q', 'linear_k', 'linear_v'):
            setattr(a, name, linear_slice(getattr(a, name), rows=ix))
        a.linear_out = linear_slice(a.linear_out, cols=ix)
        if a.position_embeddings_type == 'relative':
            a.linear_pos = linear_slice(a.linear_pos, rows=ix)
            for name in ('pos_bias_u', 'pos_bias_v'):
                p = getattr(a, name)
                setattr(a, name, nn.Parameter(p.detach()[heads].clone()))
        # relative_key distance embedding is shared across heads; retain it.
        a.num_heads = len(heads)
        if not spec['conv']:
            l.conv_module = ZeroConv()
    return m


def head_cost(a):
    hs = a.head_size
    assert a.position_embeddings_type in (None, 'relative', 'relative_key'), a.position_embeddings_type
    n = sum(hs * (p.in_features + int(p.bias is not None)) for p in (a.linear_q,a.linear_k,a.linear_v))
    n += hs * a.linear_out.out_features
    if a.position_embeddings_type == 'relative':
        n += hs * (a.linear_pos.in_features + int(a.linear_pos.bias is not None)) + 2*hs
    return n


class Gated(nn.Module):
    """Non-overlapping costs; minimum one FFN group/head per branch."""
    def __init__(self, m, group=64):
        super().__init__()
        self.model = m
        self.gates = nn.ParameterDict()
        self.costs = {}
        self.widths = {}
        self.handles = []
        self.current = {}
        self.hard = None
        self.total = count(m)
        for i, l in enumerate(layers(m)):
            for name in ('ffn1','ffn2'):
                f = getattr(l, name)
                n = f.intermediate_dense.out_features
                assert n % group == 0
                key = f'{i}_{name}'
                self.add(key, n//group, group*(f.intermediate_dense.in_features + int(f.intermediate_dense.bias is not None) + f.output_dense.out_features), group)
                self.handles.append(f.output_dense.register_forward_pre_hook(self.prehook(key)))
            a = l.self_attn
            key = f'{i}_heads'
            self.add(key, a.num_heads, head_cost(a), a.head_size)
            self.handles.append(a.linear_out.register_forward_pre_hook(self.prehook(key)))
            key = f'{i}_conv'
            self.add(key, 1, count(l.conv_module), 1)
            self.handles.append(l.conv_module.register_forward_hook(self.convhook(key)))
        self.fixed = self.total - sum(self.costs[k]*p.numel() for k,p in self.gates.items())
        assert self.fixed >= 0

    def add(self, key, n, cost, width):
        self.gates[key] = nn.Parameter(torch.full((n,), 4.0))
        self.costs[key] = cost
        self.widths[key] = width

    def prehook(self,key):
        def f(mod,args):
            x = args[0]
            z = self.current[key].repeat_interleave(self.widths[key]).to(x.dtype)
            return (x*z, *args[1:])
        return f

    def convhook(self,key):
        def f(mod,args,out):
            return out*self.current[key].to(out.dtype)
        return f

    def anchor(self,key,z):
        if key.endswith('_conv'):
            return z
        # Keep the highest-scoring unit with probability 1; avoid empty linear layers.
        i = self.gates[key].detach().argmax().reshape(1)
        return z.scatter(0,i,1.0)

    def probs(self,key):
        # Eq. 5/6: logistic temperature 1, stretch [-0.1,1.1].
        return self.anchor(key, torch.sigmoid(self.gates[key]-math.log(0.1/1.1)))

    def expected(self):
        return (self.fixed + sum(self.costs[k]*self.probs(k).sum() for k in self.gates))/self.total

    def masks(self):
        if self.hard is not None:
            return self.hard
        result = {}
        for k,p in self.gates.items():
            if self.training:
                u = torch.rand_like(p).clamp(1e-6,1-1e-6)
                t = torch.sigmoid(torch.logit(u)+p)
            else:
                t = torch.sigmoid(p)
            result[k] = self.anchor(k,(1.2*t-0.1).clamp(0,1))
        return result

    def forward(self, **kwargs):
        self.current = self.masks()
        out = self.model(**kwargs)
        self.current = {}  # autograd retains tensors used by hooks
        return out, self.expected()

    @torch.no_grad()
    def plan(self,sparsity):
        # Rank by retention probability, with minimum one unit per FFN/attention.
        budget = round(self.total*(1-sparsity))
        keep = {k:[True]*p.numel() for k,p in self.gates.items()}
        candidates = []
        for k,p in self.gates.items():
            prob = self.probs(k).cpu().tolist()
            anchor = -1 if k.endswith('_conv') else int(p.argmax())
            candidates.extend((v,k,j) for j,v in enumerate(prob) if j!=anchor)
        if self.total-sum(self.costs[k] for _,k,_ in candidates)>budget:
            raise ValueError('Target below minimum achievable size with fixed residual width/depth')
        remaining = self.total
        for _,k,j in sorted(candidates):
            c = self.costs[k]
            if remaining-c >= budget:
                keep[k][j] = False
                remaining -= c
        plan = {'format':1,'original_params':self.total,'predicted_params':remaining,'layers':[]}
        for i in range(len(layers(self.model))):
            s = {}
            for name in ('ffn1','ffn2','heads'):
                k = f'{i}_{name}'
                ids = [j for j,b in enumerate(keep[k]) if b]
                g = self.widths[k]
                s[name] = ids if name=='heads' else [j*g+h for j in ids for h in range(g)]
            s['conv'] = keep[f'{i}_conv'][0]
            plan['layers'].append(s)
        return plan, keep

    def harden(self,keep):
        self.hard = {k:torch.tensor(v,device=self.gates[k].device,dtype=torch.float32) for k,v in keep.items()}

    def detach_hooks(self):
        for h in self.handles: h.remove()
        self.handles.clear()
        self.hard = None
        self.current = {}


def save_dense(m,plan,path,proc=None):
    path = Path(path); path.mkdir(parents=True,exist_ok=True)
    assert count(m)==plan['predicted_params']
    m.config.save_pretrained(path)
    if proc is not None: proc.save_pretrained(path)
    tmp = path/'weights.tmp'; torch.save(m.state_dict(),tmp); tmp.replace(path/'weights.pt')
    tmp = path/'architecture.tmp'; tmp.write_text(json.dumps(plan,indent=2)); tmp.replace(path/'architecture.json')


def load_dense(path):
    from transformers import Wav2Vec2BertConfig, Wav2Vec2BertForCTC
    path = Path(path)
    plan = json.loads((path/'architecture.json').read_text())
    m = Wav2Vec2BertForCTC(Wav2Vec2BertConfig.from_pretrained(path))
    compact(m,plan)
    m.load_state_dict(torch.load(path/'weights.pt',map_location='cpu',weights_only=True),strict=True)
    assert count(m)==plan['predicted_params']
    return m
