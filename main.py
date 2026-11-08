import os
import time
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

RANDOM_SEED = 6
os.environ['PYTHONHASHSEED'] = str(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
tf.random.set_seed(RANDOM_SEED)

inputs = np.linspace(-2, 2, 21).reshape(-1, 1).astype(np.float32)
targets = (1.0 + np.sin(np.pi * inputs / 4.0)).astype(np.float32)

eval_inputs = np.linspace(-2, 2, 200).reshape(-1, 1).astype(np.float32)
eval_targets = 1.0 + np.sin(np.pi * eval_inputs / 4.0)

os.makedirs("grafikler", exist_ok=True)

def setup_initializer(dist_type, seed_val=RANDOM_SEED):
    if dist_type == 'normal':
        return tf.keras.initializers.RandomNormal(mean=0.0, stddev=0.5, seed=seed_val)
    elif dist_type == 'uniform':
        return tf.keras.initializers.RandomUniform(minval=-0.5, maxval=0.5, seed=seed_val)
    return 'glorot_uniform'

def setup_optimizer(algo_name, lr_rate):
    if algo_name == 'SGD':
        return tf.keras.optimizers.SGD(learning_rate=lr_rate)
    elif algo_name == 'RMSProp':
        return tf.keras.optimizers.RMSprop(learning_rate=lr_rate)
    elif algo_name == 'ADAM':
        return tf.keras.optimizers.Adam(learning_rate=lr_rate)
    return tf.keras.optimizers.SGD(learning_rate=lr_rate)

def train_and_eval(act_fn='relu', lr_rate=0.1, optimizer_algo='SGD', weight_dist='normal', depth=1, hidden_units=2, total_epochs=300):
    tf.keras.utils.set_random_seed(RANDOM_SEED)
    weight_init = setup_initializer(weight_dist, RANDOM_SEED)
    
    net = tf.keras.Sequential()
    net.add(tf.keras.Input(shape=(1,)))
    
    for _ in range(depth):
        if act_fn == 'leaky_relu':
            net.add(layers.Dense(hidden_units, kernel_initializer=weight_init))
            net.add(layers.LeakyReLU(negative_slope=0.2))
        elif act_fn == 'silu':
            net.add(layers.Dense(hidden_units, activation='swish', kernel_initializer=weight_init))
        else:
            net.add(layers.Dense(hidden_units, activation=act_fn, kernel_initializer=weight_init))
            
    net.add(layers.Dense(1, activation='linear', kernel_initializer=weight_init))
    
    opt = setup_optimizer(optimizer_algo, lr_rate)
    cost_function = tf.keras.losses.MeanSquaredError()
    x_tensor = tf.constant(inputs)
    y_tensor = tf.constant(targets)
    total_variance = float(np.sum((targets - np.mean(targets))**2))
    
    @tf.function
    def step_training():
        with tf.GradientTape() as tape:
            predicted = net(x_tensor, training=True)
            batch_loss = cost_function(y_tensor, predicted)
        gradients = tape.gradient(batch_loss, net.trainable_variables)
        opt.apply_gradients(zip(gradients, net.trainable_variables))
        return batch_loss, predicted

    training_loss_records = []
    r2_score_records = []
    
    start_clock = time.time()
    for _ in range(total_epochs):
        current_loss, current_predictions = step_training()
        loss_metric = float(current_loss)
        training_loss_records.append(loss_metric)
        residual_variance = float(np.sum((targets - current_predictions.numpy())**2))
        r2_metric = 1.0 - (residual_variance / total_variance) if total_variance > 0 else 0.0
        r2_score_records.append(r2_metric)
    execution_duration = time.time() - start_clock
    
    final_output = net(x_tensor, training=False).numpy()
    mean_sq_err = float(np.mean((targets - final_output)**2))
    root_mean_sq_err = float(np.sqrt(mean_sq_err))
    determ_coeff = r2_score_records[-1]
    dense_predictions = net(tf.constant(eval_inputs), training=False).numpy()
    
    return {
        'mse': mean_sq_err,
        'rmse': root_mean_sq_err,
        'r2': determ_coeff,
        'time': execution_duration,
        'losses': training_loss_records,
        'r2_history': r2_score_records,
        'preds': final_output,
        'preds_dense': dense_predictions
    }

def display_summary(group_title, performance_data, top_performer):
    print("\n" + "="*75)
    print(f" {group_title.upper()} ")
    print("="*75)
    print(f"{'Parametre':<25} | {'MSE':<12} | {'RMSE':<12} | {'R2':<12} | {'Süre (sn)':<10}")
    print("-" * 75)
    for param_key, metrics in performance_data.items():
        tag = "-> [EN IYI] " if param_key == top_performer else "   "
        row = f"{tag + str(param_key):<25} | {metrics['mse']:<12.6f} | {metrics['rmse']:<12.6f} | {metrics['r2']:<12.6f} | {metrics['time']:<10.3f}"
        print(row)
    print("="*75)

def export_metric_figures(save_path, figure_title, performance_metrics):
    plt_fig, sub_plots = plt.subplots(1, 3, figsize=(16, 4.4), dpi=300)
    plt_fig.suptitle(figure_title, fontsize=13, fontweight='bold', color='#1e293b', y=1.03)
    
    sub_plots[0].plot(performance_metrics['losses'], color='#0284c7', lw=2.2)
    sub_plots[0].set_yscale('log')
    sub_plots[0].set_title("Eğitim Kaybı (Logaritmik MSE)", fontsize=11, fontweight='bold', color='#0f172a')
    sub_plots[0].set_xlabel("Epoch Döngüsü", fontsize=10)
    sub_plots[0].set_ylabel("MSE Skoru (log)", fontsize=10)
    sub_plots[0].grid(True, linestyle=':', alpha=0.7)
    
    sub_plots[1].plot(eval_inputs, eval_targets, label='Teorik Hedef Eğrisi', color='#0f172a', lw=2.2)
    sub_plots[1].scatter(inputs, targets, color='#059669', s=35, zorder=5, label='Veri Seti Noktaları')
    sub_plots[1].plot(eval_inputs, performance_metrics['preds_dense'], label='Ağın Tahmin Çıktısı', color='#d97706', lw=2, linestyle='--')
    sub_plots[1].set_title(f"Fonksiyon Uyumu ($R^2={performance_metrics['r2']:.4f}$)", fontsize=11, fontweight='bold', color='#0f172a')
    sub_plots[1].set_xlabel("Giriş Değeri (p)", fontsize=10)
    sub_plots[1].set_ylabel("Çıkış Değeri (y)", fontsize=10)
    sub_plots[1].legend(fontsize=8, loc='upper left')
    sub_plots[1].grid(True, linestyle=':', alpha=0.7)
    
    sub_plots[2].plot(performance_metrics['r2_history'], color='#059669', lw=2.2)
    sub_plots[2].set_title("Epoch Bazında $R^2$ İlerlemesi", fontsize=11, fontweight='bold', color='#0f172a')
    sub_plots[2].set_xlabel("Epoch Döngüsü", fontsize=10)
    sub_plots[2].set_ylabel("Belirleme Katsayısı ($R^2$)", fontsize=10)
    sub_plots[2].set_ylim([-0.1, 1.05])
    sub_plots[2].grid(True, linestyle=':', alpha=0.7)
    
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches='tight')
    plt.close()

if __name__ == '__main__':
    act_candidates = [('Lineer', 'linear'), ('Sigmoid', 'sigmoid'), ('Hiperbolik Tanjant', 'tanh'),
                      ('ReLU', 'relu'), ('LeakyReLU', 'leaky_relu'), ('ELU', 'elu'), ('SİLU', 'silu')]
    exp1_out = {lbl: train_and_eval(act_fn=c) for lbl, c in act_candidates}
    best1 = min(exp1_out.keys(), key=lambda x: exp1_out[x]['mse'])
    display_summary("Tablo 1: Aktivasyon Fonksiyonlarının Değişimi", exp1_out, best1)
    export_metric_figures("grafikler/tablo1_en_iyi.png", f"Tablo 1 En İyi: {best1}", exp1_out[best1])
    
    lr_candidates = [0.1, 0.01, 0.001]
    exp2_out = {str(val): train_and_eval(lr_rate=val) for val in lr_candidates}
    best2 = min(exp2_out.keys(), key=lambda x: exp2_out[x]['mse'])
    display_summary("Tablo 2: Öğrenme Oranının Değişimi", exp2_out, best2)
    export_metric_figures("grafikler/tablo2_en_iyi.png", f"Tablo 2 En İyi: lr = {best2}", exp2_out[best2])
    
    opt_candidates = ['SGD', 'RMSProp', 'ADAM']
    exp3_out = {val: train_and_eval(optimizer_algo=val) for val in opt_candidates}
    best3 = min(exp3_out.keys(), key=lambda x: exp3_out[x]['mse'])
    display_summary("Tablo 3: Öğrenme Oranı Ayar Yöntemi (Optimizer) Değişimi", exp3_out, best3)
    export_metric_figures("grafikler/tablo3_en_iyi.png", f"Tablo 3 En İyi: {best3}", exp3_out[best3])
    
    dist_candidates = [('Normal', 'normal'), ('Uniform', 'uniform')]
    exp4_out = {lbl: train_and_eval(weight_dist=d) for lbl, d in dist_candidates}
    best4 = min(exp4_out.keys(), key=lambda x: exp4_out[x]['mse'])
    display_summary("Tablo 4: Ağırlık Başlangıç Dağılımı Değişimi", exp4_out, best4)
    export_metric_figures("grafikler/tablo4_en_iyi.png", f"Tablo 4 En İyi: {best4}", exp4_out[best4])
    
    depth_candidates = [1, 2, 5, 10, 20]
    exp5_out = {str(val): train_and_eval(depth=val) for val in depth_candidates}
    best5 = min(exp5_out.keys(), key=lambda x: exp5_out[x]['mse'])
    display_summary("Tablo 5: Gizli Katman Sayısının Değişimi", exp5_out, best5)
    export_metric_figures("grafikler/tablo5_en_iyi.png", f"Tablo 5 En İyi: {best5} Katman", exp5_out[best5])
    
    unit_candidates = [2, 5, 10, 20, 50]
    exp6_out = {str(val): train_and_eval(hidden_units=val) for val in unit_candidates}
    best6 = min(exp6_out.keys(), key=lambda x: exp6_out[x]['mse'])
    display_summary("Tablo 6: Gizli Katmandaki Nöron Sayısının Değişimi", exp6_out, best6)
    export_metric_figures("grafikler/tablo6_en_iyi.png", f"Tablo 6 En İyi: {best6} Nöron", exp6_out[best6])