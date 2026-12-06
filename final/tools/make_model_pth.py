import torch
O = "attempts/segformer-unet/outputs/"
ck = {"e015": torch.load(O + "e015_convnext_l_1024_jpeg_f0/best.pth", map_location="cpu", weights_only=True),
      "e020": torch.load(O + "e020_final_b_convnext_l_1024_jpeg_auxdrop_pseudo_all/best.pth", map_location="cpu", weights_only=True)}
for k, sd in ck.items():
    assert all(torch.is_tensor(v) for v in sd.values())
    print(k, len(sd), "tensors", {str(d): sum(v.dtype == d for v in sd.values()) for d in {v.dtype for v in sd.values()}})
torch.save(ck, "final/model.pth")
back = torch.load("final/model.pth", map_location="cpu", weights_only=True)
assert back.keys() == ck.keys()
print("saved final/model.pth, reloads with weights_only=True")
