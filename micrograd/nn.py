from micrograd.engine import Value
import random

class Neuron:
    def __init__(self, nin):
        self.w = [Value(random.uniform(-1, 1)) for _ in range(nin)]    # random weight values
        self.b = Value(random.uniform(-1, 1))    # bias

    def __call__(self, x):
        # zip the weights
        # multiply the concurrent values
        # sum them up and add the bias
        act = sum(wi*xi for wi, xi in zip(self.w, x)) + self.b
        
        out = act.tanh()
        return out

    def parameters(self):
        return self.w + [self.b]


class Layer:
    def __init__(self, nin, nout):
        # create a list of 'nout' number of neurons
        self.neurons = [Neuron(nin) for _ in range(nout)]

    def __call__(self, x):
        # return the activation value for each layer
        out = [n(x) for n in self.neurons]
        return out[0] if len(out) == 1 else out

    def parameters(self):
        params = []
        for neuron in self.neurons:
            ps = neuron.parameters()
            params.extend(ps)

        return params


class MLP:
    def __init__(self, nin, nouts):
        sz = [nin] + nouts    # combine the input number and the number of outputs per layer
        # each layer's output, would be the following layer's input and so on
        self.layers = [Layer(sz[i], sz[i+1]) for i in range(len(nouts))]

    def __call__(self, x):
        for layer in self.layers:
            x = layer(x)
        return x

    def parameters(self):
        params = []
        for layer in self.layers:
            ps = layer.parameters()
            params.extend(ps)

        return params