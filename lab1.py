"""实验一 PyTorch 基础与梯度下降比较
姓名：__杨丝宇______  学号：___0241121858_____  班级：_____电子信息科学与技术（产教）___  日期：__2026.11.21______
补全带编号的 TODO，保留编号注释。运行方法见对应实验说明。
"""
import torch
import matplotlib.pyplot as plt
from lab_utils import arguments, start, write_json, save_csv, save_curve


def tensor_basics():
    # TODO L1-01：创建 0 到 11 的浮点张量并变为 3×4
    a = torch.arange(0, 12, dtype=torch.float32).reshape(3, 4)
    # END TODO L1-01
    # TODO L1-02：取第 2 列并计算 a 与其转置的矩阵乘积
    column = a[:, 1]
    gram = a @ a.T
    # END TODO L1-02
    assert column.shape == (3,) and gram.shape == (3, 3)
    return dict(tensor=a.tolist(), second_column=column.tolist(), gram=gram.tolist())

def manual_fit(x, y, epochs, lr):
    w, b = torch.zeros(1, device=x.device), torch.zeros(1, device=x.device)
    history = []
    for _ in range(epochs):
        # TODO L1-03：计算线性预测和均方误差，误差取预测值减真值
        y_pred = w * x + b
        err = y_pred - y
        loss = (err ** 2).mean()
        # END TODO L1-03
        history.append(loss.item())
        # TODO L1-04：推导并计算 MSE 对 w 和 b 的解析梯度
        dw = (2 * err * x).mean()
        db = (2 * err).mean()
        # END TODO L1-04
        # TODO L1-05：用学习率更新 w 和 b，禁止使用 autograd 或优化器
        w = w - lr * dw
        b = b - lr * db
        # END TODO L1-05
    return w, b, history


def auto_fit(x, y, epochs, lr):
    # TODO L1-06：创建值为零且需要梯度的 w、b，并构造 SGD 优化器
    w = torch.zeros(1, device=x.device, requires_grad=True)
    b = torch.zeros(1, device=x.device, requires_grad=True)
    opt = torch.optim.SGD([w, b], lr=lr)
    # END TODO L1-06
    history = []
    for _ in range(epochs):
        # TODO L1-07：清空梯度，计算 MSE 并反向传播
        opt.zero_grad()
        y_pred = w * x + b
        loss = ((y_pred - y) ** 2).mean()
        loss.backward()
        # END TODO L1-07
        history.append(loss.item())
        # TODO L1-08：调用优化器更新参数
        opt.step()
        # END TODO L1-08
    return w.detach(), b.detach(), history


def main():
    parser = arguments(1, 100)
    parser.set_defaults(lr=0.1)
    args = parser.parse_args()
    if args.smoke:
        args.epochs = 3
    out, device = start(args)
    write_json(out / "tensor_checks.json", tensor_basics())
    x = torch.linspace(-1, 1, 200, device=device)
    y = 3 * x + 2 + 0.1 * torch.randn_like(x)
    wm, bm, hm = manual_fit(x, y, args.epochs, args.lr)
    wa, ba, ha = auto_fit(x, y, args.epochs, args.lr)
    rows = [dict(epoch=i+1, manual_loss=m, auto_loss=a) for i, (m, a) in enumerate(zip(hm, ha))]
    save_csv(out / "history.csv", rows)
    save_curve(out / "loss.png", rows, ["manual_loss", "auto_loss"])
    mse = lambda w, b: ((x*w+b-y)**2).mean().item()
    write_json(out / "metrics.json", dict(manual_w=wm.item(), manual_b=bm.item(),
               auto_w=wa.item(), auto_b=ba.item(), manual_mse=mse(wm,bm), auto_mse=mse(wa,ba),
               max_curve_difference=max(abs(m-a) for m,a in zip(hm,ha))))
    fig, ax = plt.subplots(figsize=(6.4, 4))
    ax.scatter(x.cpu(), y.cpu(), s=8, label="Data")
    ax.plot(x.cpu(), (x*wm+bm).cpu(), label="Manual")
    ax.plot(x.cpu(), (x*wa+ba).cpu(), "--", label="Autograd")
    ax.legend()
    ax.set(xlabel="x", ylabel="y")
    fig.tight_layout()
    fig.savefig(out / "fit.png", dpi=160)
    plt.close(fig)
    assert torch.allclose(wm, wa, atol=1e-5), "两种方法的 w 不一致"
    assert torch.allclose(bm, ba, atol=1e-5), "两种方法的 b 不一致"
    print("两种实现一致；结果已保存至", out)


if __name__ == "__main__":
    main()
