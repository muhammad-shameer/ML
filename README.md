# Learning ML from scratch

A repository of what I'm learning in the field of machine learning. I am starting with Andrej Karpathy's "Neural Networks: Zero to Hero" playlist to understand how models work instead of entirely depending on libraries.

All the credit goes to him. My code is a rewrite of his version.

## File Structure

- `micrograd/engine.py`: the `Value` class, my autograd engine
<<<<<<< HEAD
- `micrograd/nn.py`: the `Neuron`, `Layer` and `MLP` classes, built on top of the engine
- `test.py`: trains a small MLP on a tiny dataset (run it from the repo root with `python test.py`)
- `micrograd_from_scratch.ipynb`: a cleaner version of the concepts that I did myself after. It has its own copy of the code so it can be read from top to bottom
- `back_propagation.ipynb`: a raw version of the concepts. I would call this the notetaking part because I added cells and code without taking into account the flow of the overall program

If you want to read the actual stuff in a proper flow, I would suggest reading the `micrograd_from_scratch.ipynb` notebook.
=======
- `Value_Class.ipynb`: a cleaner version of the concepts that I did myself after
- `back_propagation.ipynb`: a raw version of the concepts. I would call this the notetaking part because I added cells and code without taking into account the flow of the overall program

If you want to read the actual stuff in a proper flow, I would suggest reading the `Value_Class.ipynb` notebook.
>>>>>>> ec4d5ae24c83d4c9d0900e7918a059ac85bb62dc
