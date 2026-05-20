

import torch
import pystoi
import pesq


def l2norm(mat, keepdim=False):
    return torch.norm(mat, dim=-1, keepdim=keepdim)
def SI_SNR1(x, s, eps=1e-8):
    x_zm = x - torch.mean(x, dim=-1, keepdim=True)
    s_zm = s - torch.mean(s, dim=-1, keepdim=True)

    t = torch.sum(
        x_zm * s_zm, dim=-1,
        keepdim=True) * s_zm / (l2norm(s_zm, keepdim=True) ** 2 + eps)
    return 20 * torch.log10(torch.sum(eps + l2norm(t)) / torch.sum(l2norm(x_zm - t) + eps))
def si_sdr(reference, estimate):
    reference = reference / reference.norm(dim=1, keepdim=True)
    estimate = estimate / estimate.norm(dim=1, keepdim=True)
    inner_product = (estimate * reference).sum(dim=1, keepdim=True)
    signal_power = (inner_product ** 2).sum(dim=1)
    noise_power = ((estimate - inner_product * reference) ** 2).sum(dim=1)
    si_sdr_value = 10 * torch.log10(torch.sum(signal_power) / torch.sum(noise_power))

    return si_sdr_value

def cal_stoi(clean, out):
    score = 0.0
    for i in range(clean.shape[0]):
        ref = clean[i].squeeze(0).cpu().detach().numpy()
        deg = out[i].squeeze(0).cpu().detach().numpy()
        try:
            score += pystoi.stoi(x=ref, y=deg, fs_sig=16000)
        except:
            score += 1
            print('stoi error')
    return torch.tensor(score / clean.shape[0], requires_grad=True)

def cal_pesq(clean, out):
    score = 0.0
    for i in range(clean.shape[0]):
        ref = clean[i].squeeze(0).cpu().detach().numpy()
        deg = out[i].squeeze(0).cpu().detach().numpy()
        try:
            score += pesq.pesq(ref=ref, deg=deg, fs=16000, mode='nb')
        except:
            score += 2
            print('pesq error')
    return torch.tensor(score / clean.shape[0], requires_grad=True)