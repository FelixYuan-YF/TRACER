import copy
import io

import pytest
import torch

from quant.packed_weights import (INT_DTYPES,pack_codes,unpack_codes,pack_weight,unpack_weight,tensor_bytes)
from quant.activation import export_quantized_linears,load_quantized_linears


@pytest.mark.parametrize('bits',range(2,9))
@pytest.mark.parametrize('width',[1,7,8,13,128])
def test_real_bitpacking(bits,width):
    torch.manual_seed(width)
    codes=torch.randint(0,1<<bits,(3,width),dtype=torch.uint8)
    packed=pack_codes(codes,bits)
    assert packed.numel()==3*((width*bits+7)//8)
    assert torch.equal(unpack_codes(packed,bits,width),codes)


@pytest.mark.parametrize('dtype',[torch.bfloat16,torch.float16,torch.float32,torch.float64])
@pytest.mark.parametrize('bits',[3,4,6,8])
@pytest.mark.parametrize('group',[None,7])
def test_weight_roundtrip_is_storage_bit_exact(dtype,bits,group):
    torch.manual_seed(42)
    codes=torch.randint(-(1<<(bits-1)),1<<(bits-1),(5,35))
    scales=torch.rand(5,1 if group is None else 5).repeat_interleave(35 if group is None else 7,1)
    weight=(codes*scales).to(dtype)
    weight[:,0]=0.
    weight[:,1]=-0.
    packed=pack_weight(weight,bits,group,row_chunk_size=2)
    restored=unpack_weight(packed)
    assert torch.equal(weight.view(INT_DTYPES[dtype]),restored.view(INT_DTYPES[dtype]))
    for row in range(5):
        assert torch.equal(unpack_weight(packed,row_start=row,row_stop=row+1).view(INT_DTYPES[dtype]),weight[row:row+1].view(INT_DTYPES[dtype]))


def test_group_padding_does_not_introduce_an_extra_level():
    weight=torch.tensor([[1.,2.,3.,4., 1.,2.,3.]])
    assert torch.equal(unpack_weight(pack_weight(weight,2,4)),weight)


def test_full_grid_with_positive_and_negative_zero_fits_declared_bits():
    weight=torch.tensor([[-4.,-3.,-2.,-1.,0.,1.,2.,3.,-0.]],dtype=torch.bfloat16)
    packed=pack_weight(weight,3)
    assert packed['counts'].item()==8
    assert torch.equal(weight.view(torch.int16),unpack_weight(packed).view(torch.int16))


def test_refuses_unquantized_weights_and_corruption():
    with pytest.raises(ValueError,match='distinct'):
        pack_weight(torch.arange(16,dtype=torch.float32)[None,:],3)
    with pytest.raises(ValueError,match='non-finite'):
        pack_weight(torch.tensor([[float('nan')]]),4)
    packed=pack_weight(torch.zeros(2,11),3)
    invalid=copy.deepcopy(packed)
    invalid['qweight'][0,0]=1
    with pytest.raises(ValueError,match='unused'):
        unpack_weight(invalid)
    invalid=copy.deepcopy(packed)
    invalid['qweight'][0,-1]=128
    with pytest.raises(ValueError,match='padding'):
        unpack_weight(invalid)


def test_packed_loader_matches_floating_forward_and_file_size():
    torch.manual_seed(1)
    model=torch.nn.Module()
    model.blocks=torch.nn.ModuleList([torch.nn.Linear(1024,32,bias=False,dtype=torch.bfloat16)])
    sizes={}
    for bits in (3,4):
        with torch.no_grad():
            model.blocks[0].weight.copy_(torch.randint(-(1<<(bits-1)),1<<(bits-1),(32,1024))*.125)
        original=model.blocks[0].weight.detach().clone()
        payload=export_quantized_linears(model,bits=bits,storage='packed')
        buffer=io.BytesIO()
        torch.save(payload,buffer)
        sizes[bits]=buffer.tell()
        payload=torch.load(io.BytesIO(buffer.getvalue()),weights_only=True)
        x=torch.randn(2,1024,dtype=torch.bfloat16)
        expected=model.blocks[0](x)
        with torch.no_grad(): model.blocks[0].weight.zero_()
        load_quantized_linears(model,payload)
        assert torch.equal(original.view(torch.int16),model.blocks[0].weight.view(torch.int16))
        assert torch.equal(expected,model.blocks[0](x))
        assert tensor_bytes(payload)<original.numel()*original.element_size()/2
    assert sizes[3]<sizes[4]




def test_w4_nibbles_and_odd_row_padding():
    packed=torch.tensor([[0xBA,0x0C],[0x10,0x0F]],dtype=torch.uint8)
    assert unpack_codes(packed,4,3).tolist()==[[10,11,12],[0,1,15]]
    packed[1,-1] |= 0x10
    with pytest.raises(ValueError,match='padding'): unpack_codes(packed,4,3)


def test_w3_cross_byte_codes_and_padding():
    packed=torch.tensor([[0x88,0xC6,0xFA]],dtype=torch.uint8)
    assert unpack_codes(packed,3,8).tolist()==[list(range(8))]
    with pytest.raises(ValueError,match='padding'): unpack_codes(packed,3,7)
    packed[0,-1]=0x1A
    assert unpack_codes(packed,3,7).tolist()==[list(range(7))]
