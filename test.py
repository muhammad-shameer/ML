from micrograd.nn import MLP

xs = [
    [2.0, 3.0, -1.0],
    [3.0, -1.0, 0.5],
    [0.5, 1.0, 1.0],
    [1.0, 1.0, -1.0]
]
ys = [1.0, -1.0, -1.0, 1.0]

mlp = MLP(3, [4, 4, 1])

for k in range(20):
    ypred = [mlp(x) for x in xs]
    loss = sum((yout - ygt)**2 for ygt, yout in zip(ys, ypred))

    for param in mlp.parameters():
        param.grad = 0.0

    loss.backward()

    for param in mlp.parameters():
        param.data += -0.01 * param.grad

    print(k, loss.data)

print([y.data for y in ypred])
print(ys)