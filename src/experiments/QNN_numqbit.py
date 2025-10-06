import time

import jax
import jax.numpy as jnp
import optax
import jaxlib
import pennylane as qml
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import OneHotEncoder
import matplotlib
import matplotlib.pyplot as plt


# Define the autoencoder neural network
class Autoencoder(nn.Module):
    def __init__(self, input_size=25, h1=11, h2=5):
        super(Autoencoder, self).__init__()
        self.h1 = h1
        self.h2 = h2
        self.input_size = input_size
        self.encoder = nn.Sequential(
            nn.Linear(self.input_size, self.h1),
            nn.Linear(self.h1, self.h2),

        )
        self.decoder = nn.Sequential(
            nn.Linear(self.h2, self.h1),
            nn.Linear(self.h1, self.input_size),
        )

    def forward(self, x):
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded


def embedding(x, wires):
    wires = list(wires)
    qml.templates.AngleEmbedding(x, wires=wires)


def entanglement(wires,entanglement_type='linear'):
    N = len(wires)

    if entanglement_type=='linear':
        for i in range(N-1):
            qml.CNOT(wires=[wires[i], wires[i + 1]])

    elif entanglement_type=='circular':
        for i in range(N-1):
            qml.CNOT(wires=[wires[i], wires[i + 1]])
        qml.CNOT(wires=[wires[N-1], wires[0]])

    elif entanglement_type=='full':
        for i in range(N-1):
            for j in range(i+1,N):
                qml.CNOT(wires=[wires[i], wires[j]])


def hardware_efficient_ansatz(theta, wires):
    N = len(wires)
    assert len(theta) == 3 * N
    for i in range(N):
        qml.RX(theta[3 * i], wires=wires[i])
    entanglement(wires,entanglement_type='circular')
    for i in range(N):
        qml.RZ(theta[3 * i + 1], wires=wires[i])
    entanglement(wires,entanglement_type='circular')
    for i in range(N):
        qml.RX(theta[3 * i + 2], wires=wires[i])
    entanglement(wires,entanglement_type='circular')


def get_ansatz(ansatz, n_qubits):
    if ansatz == 'hardware_efficient':
        return hardware_efficient_ansatz, 3 * n_qubits
    # elif ansatz == 'tfim':
    #     return tfim_ansatz, 2
    # elif ansatz == 'ltfim':
    #     return ltfim_ansatz, 3


def create_circuit(n_qubits,backend,layers,ansatz,ibm_device=None, ibm_token=None):
    if backend == 'jax':
        device = qml.device("default.qubit", wires=n_qubits)
    # elif backend == 'ibmq':
    #     device = qml.device('qiskit.ibmq', wires=n_qubits, backend=ibm_device,
    #                         ibmqx_token=ibm_token, hub=IBM_QISKIT_HUB,
    #                         group=IBM_QISKIT_GROUP, project=IBM_QISKIT_PROJECT)
    # elif backend == 'fake':
    #     fake_backend = FakeSherbrooke()
    #     noise_model = noise.NoiseModel.from_backend(fake_backend)
    #
    #     #backend_from_real_provider = provider.get_backend('ibmq_sherbrooke')
    #     #noise_model = noise.NoiseModel.from_backend(backend_from_real_provider)
    #     device = qml.device('qiskit.aer', wires=n_qubits,  noise_model=noise_model)
    else:
        raise ValueError(f"Backend {backend} is unknown")
    ansatz, params_per_layer = get_ansatz(ansatz,n_qubits)

    @qml.qnode(device, interface='jax')
    def circuit(x, theta):

        embedding(x, wires=range(n_qubits))
        for i in range(layers):
            ansatz(theta[i * params_per_layer: (i + 1) * params_per_layer], wires=range(n_qubits))
        return [qml.expval(qml.PauliZ(wires=0)),qml.expval(qml.PauliZ(wires=1))]

    return jax.jit(circuit)


# @jax.jit
# def cross_entropy_loss(y_true, y_pred):
#     return -jnp.mean(jnp.sum(jnp.log(y_pred) * y_true, axis=1))

@jax.jit
def cross_entropy_loss(y_true, y_pred, eps=1e-9):
    y_pred = jnp.clip(y_pred, eps, 1.0 - eps)
    return -jnp.mean(jnp.sum(jnp.log(y_pred) * y_true, axis=1))

@jax.jit
def rmse(X, y, theta):
    y_pred = qnn(X, theta)
    return jnp.sqrt(jnp.mean(jnp.square(y - y_pred)))
    #return jnp.mean((y - y)**2)


@jax.jit
def calculate_ce_cost(X, y, theta):
    yp = jnp.array(qnn(X, theta)).T
    yp = jax.nn.softmax(yp)
    cost = cross_entropy_loss(y, yp)
    #cost = rmse(y, yp)
    return cost


@jax.jit
def calculate_accuracy(X, y, theta):
    yp = qnn(X, theta)
    yp = jax.nn.softmax(yp)
    yp = jnp.argmax(yp, axis=1)
    y = jnp.argmax(y, axis=1)
    total_samples = len(y)
    correct = jnp.sum(y==yp)
    acc = correct/total_samples
    return acc


# Optimization update step
@jax.jit
def optimizer_update(opt_state, params, x, y):
    loss, grads = jax.value_and_grad(lambda theta: calculate_ce_cost(x, y, theta))(params)
    updates, opt_state = optimizer.update(grads, opt_state)
    params = optax.apply_updates(params, updates)
    return params, opt_state, loss


def save_run(path, l):
    text = '_'.join(l)
    with open(path, "a+") as f:
        print(text, sep='\n', file=f)


if __name__ == '__main__':
    matplotlib.use("tkagg")

    # Params
    test_size = 0.20
    random_state = 42
    numero_di_qubit = 9
    lr_ae = 0.001
    num_epochs_ae = 700
    batch_size_ae = 16
    runs = 5  # Number of runs
    epochs = 300  # Number of epochs
    lr = 0.04

    #QNN
    backend = 'jax'  # backend
    layers = 2  # layers
    varform = 'hardware_efficient'  # varform

    list_num_qbit = [5]
    for q in list_num_qbit:
        numero_di_qubit = q

        qnn_tmp = create_circuit(numero_di_qubit, backend, layers, varform)  # quantum circuit
        qnn_batched = jax.vmap(qnn_tmp, (0, None))  # apply vmap on x (first circuit param)
        jax.jit(qnn_batched)  # Jit for faster execution
        qnn = qnn_batched
        optimizer = optax.adam(learning_rate=lr)  # optimizer

        print(f"Using {numero_di_qubit} qubits")

        # Seeds
        np.random.seed(random_state)
        torch.manual_seed(random_state)
        random.seed(random_state)

        # Load and preprocess the data
        data = pd.read_csv("../../data/Cleveland Dataset.csv")
        X = data.drop(columns=["target"]).values
        y = data["target"].values.reshape(-1, 1)

        # Categorical
        X_cat = data[['ca', 'sex', 'fbs', 'restecg', 'cp', 'thal', 'exang', 'slope']]

        # Split the data into training and testing sets
        X_train, X_test, y_train, y_test = train_test_split(X_cat, y, test_size=test_size, random_state=random_state)
        scalerOHE = OneHotEncoder(sparse_output=False)  # _output
        X_train_std = scalerOHE.fit_transform(X_train)
        X_test_std = scalerOHE.transform(X_test)

        # Initialize the autoencoder and define the loss function and optimizer
        autoencoder = Autoencoder(h2=numero_di_qubit)
        criterion = nn.MSELoss()
        optimizer_ae = optim.Adam(autoencoder.parameters(), lr_ae)

        # Train the model
        for epoch in range(num_epochs_ae):
            loss_tot = 0
            for i in range(0, len(X_train_std), batch_size_ae):
                # Get the batch
                batch_X = torch.FloatTensor(X_train_std[i:i + batch_size_ae])
                optimizer_ae.zero_grad(set_to_none=True)
                # Forward pass
                outputs = autoencoder(batch_X)
                loss = criterion(outputs, batch_X)

                # Backward pass and optimization
                loss.backward()
                optimizer_ae.step()
                loss_tot += loss.item() * (len(batch_X))

            loss_tot = loss_tot / len(X_train_std)
            # Print the loss every 10 epochs
            # if (epoch + 1) % 100 == 0:
            #     print('Epoch [{}/{}], Loss: {:.4f}'.format(epoch + 1, num_epochs_ae, loss_tot))

        # Create encoded data
        encoded_data = autoencoder.encoder(torch.from_numpy(X_train_std).float()).detach().numpy()
        encoded_data_test = autoencoder.encoder(torch.from_numpy(X_test_std).float()).detach().numpy()

        encoded_data = jnp.array(encoded_data)  # JAX
        encoded_data_test = jnp.array(encoded_data_test)  # JAX

        # Define other parameters
        criterion = nn.CrossEntropyLoss()  # Cross-entropy loss for classification
        losses = np.zeros(runs, dtype=np.float32)
        f1 = np.zeros(runs, dtype=np.float32)
        test_acc = np.zeros(runs, dtype=np.float32)
        train_acc = np.zeros(runs, dtype=np.float32)

        # # Randomly sample indices
        # sampled_indices = random.sample(range(len(encoded_data)), int(len(encoded_data)))
        #
        # # Take a random subset of the dataset using sampled indices
        # subset_train = torch.tensor([encoded_data[i] for i in sampled_indices])
        # subset_train_y_train = torch.tensor([y_train[i] for i in sampled_indices])
        sampled_indices = np.random.choice(len(encoded_data), size=len(encoded_data), replace=False)
        subset_train = encoded_data[sampled_indices]  # jnp array
        subset_train_y_train = y_train[sampled_indices]  # numpy -> vede sotto OHE

        # One-hot con sklearn (np.ndarray) -> JAX (jnp.array, float32)
        scalerY = OneHotEncoder(sparse_output=False)
        y_train_ohe = scalerY.fit_transform(subset_train_y_train)  # np (N, 2)
        y_test_ohe = scalerY.transform(y_test)  # np (Ntest, 2)

        # Converti a JAX e imposta dtype float32 (coerente con optax/jax)
        y_train_ohe = jnp.asarray(y_train_ohe, dtype=jnp.float32)
        y_test_ohe = jnp.asarray(y_test_ohe, dtype=jnp.float32)

        # (opzionale ma pulito) assicura anche che gli input siano jax float32
        subset_train = jnp.asarray(subset_train, dtype=jnp.float32)
        encoded_data_test = jnp.asarray(encoded_data_test, dtype=jnp.float32)
        assert isinstance(subset_train, jax.Array)
        assert isinstance(y_train_ohe, jax.Array)
        for i in range(runs):
            print(f'Run {i}\n, qbit: {q}')
            start_time = time.time()


            # Seed
            key = jax.random.PRNGKey(i)

            # get number of circuit params
            _, params_per_layer = get_ansatz(varform, numero_di_qubit)

            # initialize circuit params
            initial_params = jax.random.normal(key, shape=(layers * params_per_layer,))
            params = jnp.copy(initial_params)

            # initialize optimizer
            opt_state = optimizer.init(initial_params)

            # Train the model
            for epoch in range(epochs):
                params, opt_state, cost = optimizer_update(opt_state, params, subset_train, y_train_ohe)
                if epoch % 10 == 0:
                    # print(f'epoch: {epoch} - loss: {float(cost):.6f}')
                    y_predict = np.asarray(jnp.argmax(jax.nn.softmax(jnp.array(qnn(subset_train, params)).T), axis=1))
                    train_acc[i] = accuracy_score(subset_train_y_train.ravel(), y_predict)
                    y_pred_test = np.asarray(jnp.argmax(jax.nn.softmax(jnp.array(qnn(encoded_data_test, params)).T), axis=1))
                    losses[i] = float(cross_entropy_loss(y_test_ohe, jax.nn.softmax(jnp.array(qnn(encoded_data_test, params)).T)))
                    test_acc[i] = accuracy_score(y_test.ravel(), y_pred_test)
                    f1[i] = f1_score(y_test.ravel(), y_pred_test)
                #
                #     print(f'Train acc: {train_acc[i]}')
                #     print(f'Test loss: {losses[i]}')
                #     print(f'Test acc: {test_acc[i]}')
                #     print(f'F1: {f1[i]}')
        print('Total time: {:.2f} s'.format((time.time() - start_time)/runs))
        # Count the number of parameters in the network
        print("Total number of parameters in the network:", int(q*layers))

        # Separate percentage and accuracy values
        print(f'Mean train_acc: {train_acc.mean().tolist()}')
        print(f'Mean test_acc: {test_acc.mean().tolist()}')
        print(f'Mean loss: {losses.mean().tolist()}')
        print(f'Mean f1: {f1.mean().tolist()}')

