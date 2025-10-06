import matplotlib
matplotlib.use("tkagg")

import matplotlib.pyplot as plt
import numpy as np
import os

def generate_sensitivity_plots(save_dir="./"):
    """
    Genera due grafici e li salva in save_dir:
      - sensitivity_accuracy_f1.png: accuracy and F1 vs AE latent dimension
      - sensitivity_time_params.png: training time (log scale) and #params vs AE latent dimension (twin y-axis)

    I dati sono presi dalle tabelle fornite dall'utente e riscritti qui come variabili.
    """
    # --- dati (riscritti come variabili) ---
    dim_ae = np.array([2, 3, 4, 5, 6, 7, 8, 9, 10])

    # Accuracy
    acc_mlp = np.array([0.8295, 0.8196, 0.8360, 0.8229, 0.8524, 0.8622, 0.8524, 0.8721, 0.8688])
    acc_transformer = np.array([0.8327, 0.8196, 0.8163, 0.8262, 0.8196, 0.8360, 0.8196, 0.8327, 0.7377])
    acc_qnn = np.array([0.8360, 0.8196, 0.8360, 0.8524, 0.8491, 0.8786, 0.8721, 0.9016, 0.8590])

    # F1-score
    f1_mlp = np.array([0.8219, 0.8135, 0.8275, 0.8199, 0.8524, 0.8634, 0.8524, 0.8738, 0.8709])
    f1_transformer = np.array([0.8280, 0.8133, 0.8157, 0.8298, 0.8146, 0.8354, 0.8215, 0.8296, 0.7327])
    f1_qnn = np.array([0.8275, 0.8135, 0.8333, 0.8562, 0.8485, 0.8853, 0.8760, 0.9059, 0.8668])

    # Training time (convertendo le virgole decimali in punti)
    # Dati originali con virgole per i decimali --> convertiti a float
    time_mlp = np.array([0.15, 0.15, 0.15, 0.2, 0.15, 0.1, 0.1, 0.1, 0.15])
    time_transformer = np.array([1.6, 2.0, 2.15, 2.7, 3.25, 3.25, 3.55, 3.4, 3.7])
    time_qnn = np.array([0.25, 0.5, 1.15, 2.5, 5.3, 17.7, 25.35, 48.8, 95.4])

    # Numero di parametri
    params_mlp = np.array([92, 110, 128, 146, 164, 182, 200, 218, 236])
    params_transformer = np.array([7762, 7780, 7798, 7816, 7834, 7852, 7870, 7888, 7906])
    params_qnn = np.array([16, 24, 32, 40, 48, 56, 64, 72, 80])

    # --- Plot 1: Accuracy + F1 ---
    fig1, ax1 = plt.subplots(figsize=(8, 5))
    # Accuracy
    # Definisci i colori tenui per ogni modello
    color_mlp = '#9B7EBD'  # Violetto
    color_transformer = '#6EBF8B'  # Verde
    color_qnn = '#E57373'  # Rosso

    # Accuracy (linea continua)
    l1 = ax1.plot(dim_ae, acc_mlp, marker='o', color=color_mlp, label='Acc MLP')
    l2 = ax1.plot(dim_ae, acc_transformer, marker='o', color=color_transformer, label='Acc Transformer')
    l3 = ax1.plot(dim_ae, acc_qnn, marker='o', color=color_qnn, label='Acc QNN')

    # F1 (linea tratteggiata, stesso colore del modello)
    l4 = ax1.plot(dim_ae, f1_mlp, marker='x', linestyle='--', color=color_mlp, label='F1 MLP')
    l5 = ax1.plot(dim_ae, f1_transformer, marker='x', linestyle='--', color=color_transformer, label='F1 Transformer')
    l6 = ax1.plot(dim_ae, f1_qnn, marker='x', linestyle='--', color=color_qnn, label='F1 QNN')

    ax1.set_xlabel('Latent dimension of Autoencoder (n)')
    ax1.set_ylabel('Metric value (accuracy / F1)')
    ax1.set_title('Sensitivity analysis: Accuracy and F1 vs AE latent dimension')
    ax1.set_xticks(dim_ae)
    ax1.set_ylim(0.70, 0.94)
    # ax1.grid(True, linestyle=':', linewidth=0.5)
    ax1.legend(loc='best', fontsize='small')

    file1 = os.path.join(save_dir, "../data/output/sensitivity_accuracy_f1.pdf")
    fig1.tight_layout()
    fig1.savefig(file1, dpi=300)

    # --- Plot 2: Time + #params (twin y-axis) ---
    fig2, ax_time = plt.subplots(figsize=(8, 5))
    ltime_mlp = ax_time.plot(dim_ae, time_mlp, color=color_mlp, marker='o', label='Time MLP (s)')
    ltime_trans = ax_time.plot(dim_ae, time_transformer, color=color_transformer, marker='o', label='Time Transformer (s)')
    ltime_qnn = ax_time.plot(dim_ae, time_qnn, color=color_qnn, marker='o', label='Time QNN (s)')
    ax_time.set_xlabel('Latent dimension of Autoencoder (n)')
    ax_time.set_ylabel('Training time (s) [log scale]')
    ax_time.set_yscale('log')
    ax_time.set_xticks(dim_ae)
    # ax_time.grid(True, linestyle=':', linewidth=0.5, which='both')
    ax_time.set_title('Sensitivity analysis: Training time and #params vs AE latent dimension')

    # twin axis per i parametri
    ax_params = ax_time.twinx()
    lparams_mlp = ax_params.plot(dim_ae, params_mlp, color=color_mlp,marker='x', linestyle='--', label='Params MLP')
    lparams_trans = ax_params.plot(dim_ae, params_transformer, color=color_transformer,marker='x', linestyle='--', label='Params Transformer')
    lparams_qnn = ax_params.plot(dim_ae, params_qnn, color=color_qnn, marker='x', linestyle='--', label='Params QNN')
    ax_params.set_ylabel('Number of parameters')

    # Costruisco una leggenda combinata
    lines = ltime_mlp + ltime_trans + ltime_qnn + lparams_mlp + lparams_trans + lparams_qnn
    labels = [l.get_label() for l in lines]
    ax_time.legend(lines, labels, loc='upper left', fontsize='small')

    file2 = os.path.join(save_dir, "../data/output/sensitivity_time_params.pdf")
    fig2.tight_layout()
    fig2.savefig(file2, dpi=300)

    plt.show()

    return file1, file2


# Esegui la funzione per generare e mostrare i plot
file1, file2 = generate_sensitivity_plots()
