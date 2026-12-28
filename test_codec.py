"""Lossless round trips on awkward exponent distributions, plus fused accuracy. Run: python test_codec.py"""
from codec import *
def bits(v):return v.to(t.int32).to(t.int16).view(t.bfloat16)
def cases(shape):
    g=t.Generator('cuda').manual_seed(0);r=lambda hi:t.randint(0,hi,shape,device='cuda',generator=g)
    yield 'all bit patterns',bits(r(65536))
    yield 'one exponent',bits((r(2)<<15)|(120<<7)|r(128))
    yield 'all zero',bits(r(1))
    e=t.full(shape,121,device='cuda');e.view(-1)[::50021]=3;e.view(-1)[-1]=255
    yield 'rare exponents',bits((r(2)<<15)|(e<<7)|r(128))
    yield 'normal weights',(t.randn(shape,device='cuda',generator=g)*.03).bfloat16()
    yield 'all literals set',bits(t.full(shape,(1<<15)|(120<<7)|127,device='cuda'))
def main():
    same=lambda a,b:t.equal(a.view(t.int16),b.view(t.int16)) # bitwise, so NaNs count
    for shape in [(1024,1024),(1000,3072),(4,256)]:
        for name,w in cases(shape):
            for L in dict.fromkeys([0,8,32,64,shape[1]//32]):
                if w.numel()%(32*L if L else 1024):continue
                p=Packed(w,L);assert same(p.get(),w),(name,shape,L)
                if L==32 and shape[1]==1024:
                    ids=t.tensor([[0,shape[0]-1,7],[7,1,2]],device='cuda');assert same(p.rows(ids),w[ids]),name
                if L*32==shape[1] and name=='normal weights':
                    x=t.randn(shape[1],device='cuda',dtype=t.bfloat16);ref=w.double()@x.double()
                    a=(p.get(x=x).double()-ref).abs().mean();b=((w@x).double()-ref).abs().mean()
                    assert a<=b*1.1+1e-9,(shape,float(a),float(b))
    print('ok')
if __name__=='__main__':
    with t.cuda.stream(t.cuda.Stream()),t.inference_mode():main()
