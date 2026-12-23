"""
MNIST El Yazısı Rakam Tanıma - Yapay Sinir Ağı (YSA) Uygulaması

Bu betik aşağıdaki aşamaları sırasıyla gerçekleştirir:
1. Veri setinin hazırlanması (yükleme, boyut analizi, 5 örnek görselleştirme, normalizasyon)
2. Yapay sinir ağı modelinin oluşturulması (Giriş + 2 Gizli ReLU Katmanı + 10 Nöronlu Softmax Çıkış)
3. Modelin eğitilmesi (Adam, 5 epoch, batch size 64, Sparse Categorical Crossentropy, Accuracy)
4. Modelin test edilmesi, grafiklerin ve 5 test tahmininin kaydedilmesi
"""

import io
import json
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def set_reproducibility(seed: int = 42) -> None:
    """Tekrarlanabilir sonuçlar için rastgelelik tohumlarını ayarlar."""
    tf.keras.utils.set_random_seed(seed)


def save_sample_images(x_train: np.ndarray, y_train: np.ndarray, save_path: Path) -> None:
    """Eğitim veri setinden 5 örnek görüntüyü etiketleriyle birlikte kaydeder."""
    fig, axes = plt.subplots(1, 5, figsize=(12, 3))
    fig.suptitle("MNIST Eğitim Veri Setinden 5 Örnek Görüntü", fontsize=14, fontweight="bold")

    for i in range(5):
        axes[i].imshow(x_train[i], cmap="gray")
        axes[i].set_title(f"Etiket: {y_train[i]}", fontsize=12)
        axes[i].axis("off")

    plt.tight_layout(rect=[0, 0, 1, 0.90])
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def build_model() -> keras.Model:
    """MNIST sınıflandırması için tam bağlantılı yapay sinir ağı modeli oluşturur."""
    model = keras.Sequential(
        [
            layers.Input(shape=(28, 28), name="giris_katmani"),
            layers.Flatten(name="duzlestirme_katmani"),
            layers.Dense(128, activation="relu", name="gizli_katman_1"),
            layers.Dense(64, activation="relu", name="gizli_katman_2"),
            layers.Dense(10, activation="softmax", name="cikis_katmani"),
        ],
        name="MNIST_YSA_Modeli",
    )
    return model


def save_training_plots(history: keras.callbacks.History, save_path: Path) -> None:
    """Eğitim doğruluğu ve eğitim kaybı grafiklerini kaydeder."""
    epochs = range(1, len(history.history["accuracy"]) + 1)
    acc = history.history["accuracy"]
    loss = history.history["loss"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))
    fig.suptitle("Model Eğitim Süreci Grafikleri (5 Epoch)", fontsize=14, fontweight="bold")

    # Eğitim Doğruluğu Grafiği
    ax1.plot(epochs, acc, marker="o", linewidth=2.2, color="#1f77b4", label="Eğitim Doğruluğu")
    for x_val, y_val in zip(epochs, acc):
        ax1.annotate(f"{y_val:.4f}", (x_val, y_val), textcoords="offset points", xytext=(0, 10), ha="center", fontsize=9)
    ax1.set_title("Eğitim Doğruluğu (Accuracy)", fontsize=12)
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Doğruluk (Accuracy)")
    ax1.set_xticks(list(epochs))
    ax1.margins(x=0.12)
    ax1.set_ylim(min(acc) - 0.02, min(1.015, max(acc) + 0.028))
    ax1.grid(True, linestyle="--", alpha=0.5)
    ax1.legend(loc="lower right")

    # Eğitim Kaybı Grafiği
    ax2.plot(epochs, loss, marker="s", linewidth=2.2, color="#d62728", label="Eğitim Kaybı")
    for x_val, y_val in zip(epochs, loss):
        ax2.annotate(f"{y_val:.4f}", (x_val, y_val), textcoords="offset points", xytext=(0, 10), ha="center", fontsize=9)
    ax2.set_title("Eğitim Kaybı (Loss)", fontsize=12)
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Kayıp (Loss)")
    ax2.set_xticks(list(epochs))
    ax2.margins(x=0.12)
    ax2.set_ylim(max(0, min(loss) - 0.03), max(loss) + 0.055)
    ax2.grid(True, linestyle="--", alpha=0.5)
    ax2.legend(loc="upper right")

    plt.tight_layout(rect=[0, 0, 1, 0.92])
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_test_predictions(
    model: keras.Model,
    x_test: np.ndarray,
    y_test: np.ndarray,
    indices: list[int],
    save_path: Path,
) -> list[dict]:
    """Test setinden seçilen 5 görüntünün tahminlerini görselleştirir ve sonuç listesini döndürür."""
    selected_images = x_test[indices]
    selected_labels = y_test[indices]
    predictions = model.predict(selected_images, verbose=0)

    results = []
    fig, axes = plt.subplots(1, len(indices), figsize=(13, 3.4))
    fig.suptitle("Test Veri Setinden 5 Görüntü İçin Model Tahminleri", fontsize=14, fontweight="bold")

    for i, idx in enumerate(indices):
        probs = predictions[i]
        pred_label = int(np.argmax(probs))
        true_label = int(selected_labels[i])
        confidence = float(probs[pred_label]) * 100.0
        is_correct = pred_label == true_label

        results.append(
            {
                "test_indeksi": idx,
                "gercek_etiket": true_label,
                "tahmin_edilen": pred_label,
                "guven_orani_yuzde": round(confidence, 2),
                "dogru_mu": is_correct,
            }
        )

        title_color = "#1b7a2f" if is_correct else "#c62828"
        axes[i].imshow(selected_images[i], cmap="gray")
        axes[i].set_title(
            f"Tahmin: {pred_label} (%{confidence:.2f})\nGerçek: {true_label}",
            fontsize=11,
            color=title_color,
            fontweight="bold",
        )
        axes[i].axis("off")

    plt.tight_layout(rect=[0, 0, 1, 0.88])
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    return results


def main() -> None:
    set_reproducibility(42)

    log_lines: list[str] = []

    def log(text: str = "") -> None:
        print(text)
        log_lines.append(text)

    log("=" * 65)
    log("AŞAMA 1 – VERİ SETİNİN HAZIRLANMASI")
    log("=" * 65)

    # 1. MNIST veri setini yükle
    (x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()

    # 2. Eğitim ve test verilerinin boyutlarını ekrana yazdır
    log(f"Eğitim görüntüleri boyutu (x_train): {x_train.shape}")
    log(f"Eğitim etiketleri boyutu  (y_train): {y_train.shape}")
    log(f"Test görüntüleri boyutu   (x_test) : {x_test.shape}")
    log(f"Test etiketleri boyutu    (y_test) : {y_test.shape}")
    log(f"Normalizasyon öncesi piksel aralığı: [{x_train.min()}, {x_train.max()}]")

    # 3. Veri setinden 5 örnek görüntüyü etiketleriyle birlikte kaydet
    sample_img_path = OUTPUT_DIR / "ornek_goruntuler.png"
    save_sample_images(x_train, y_train, sample_img_path)
    log(f"5 örnek eğitim görüntüsü kaydedildi: {sample_img_path.name}")

    # 4. Görüntüleri normalize et (0-255 -> 0.0-1.0)
    x_train_norm = x_train.astype("float32") / 255.0
    x_test_norm = x_test.astype("float32") / 255.0
    log(f"Normalizasyon sonrası piksel aralığı: [{x_train_norm.min():.1f}, {x_train_norm.max():.1f}]")

    log()
    log("=" * 65)
    log("AŞAMA 2 – YAPAY SİNİR AĞI MODELİNİN OLUŞTURULMASI")
    log("=" * 65)

    model = build_model()
    summary_buf = io.StringIO()
    model.summary(print_fn=lambda line: summary_buf.write(line + "\n"))
    summary_text = summary_buf.getvalue().rstrip()
    log(summary_text)

    log()
    log("=" * 65)
    log("AŞAMA 3 – MODELİN EĞİTİLMESİ")
    log("=" * 65)

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    epochs = 5
    batch_size = 64
    log(f"Optimizer      : Adam")
    log(f"Loss Function  : sparse_categorical_crossentropy")
    log(f"Metrics        : ['accuracy']")
    log(f"Epochs         : {epochs}")
    log(f"Batch Size     : {batch_size}")
    log()

    history = model.fit(
        x_train_norm,
        y_train,
        epochs=epochs,
        batch_size=batch_size,
        verbose=2,
    )

    log("\nEpoch Bazlı Eğitim Sonuçları:")
    for ep in range(epochs):
        ep_loss = history.history["loss"][ep]
        ep_acc = history.history["accuracy"][ep]
        log(f"  Epoch {ep + 1}/{epochs} -> Loss: {ep_loss:.4f} | Accuracy: {ep_acc:.4f} (%{ep_acc * 100:.2f})")

    log()
    log("=" * 65)
    log("AŞAMA 4 – MODELİN TEST EDİLMESİ VE GÖRSELLEŞTİRİLMESİ")
    log("=" * 65)

    test_loss, test_accuracy = model.evaluate(x_test_norm, y_test, verbose=0)
    log(f"Test Kaybı (Test Loss)        : {test_loss:.4f}")
    log(f"Test Doğruluğu (Test Accuracy): {test_accuracy:.4f} (%{test_accuracy * 100:.2f})")

    # Eğitim doğruluğu ve kayıp grafiklerini kaydet
    training_plot_path = OUTPUT_DIR / "egitim_grafikleri.png"
    save_training_plots(history, training_plot_path)
    log(f"Eğitim grafikleri kaydedildi  : {training_plot_path.name}")

    # Test veri setinden 5 farklı görüntü seç ve tahminleri kaydet
    test_indices = [0, 1, 2, 3, 4]
    pred_plot_path = OUTPUT_DIR / "test_tahminleri.png"
    prediction_results = save_test_predictions(model, x_test_norm, y_test, test_indices, pred_plot_path)
    log(f"Test tahmin grafiği kaydedildi: {pred_plot_path.name}")

    log("\nTest Veri Setinden 5 Görüntü İçin Tahmin Sonuçları:")
    log(f"{'Test İndeksi':<14} {'Gerçek Etiket':<15} {'Tahmin':<10} {'Güven (%)':<12} {'Durum'}")
    log("-" * 62)
    for item in prediction_results:
        status = "Doğru" if item["dogru_mu"] else "Yanlış"
        log(
            f"{item['test_indeksi']:<14} "
            f"{item['gercek_etiket']:<15} "
            f"{item['tahmin_edilen']:<10} "
            f"%{item['guven_orani_yuzde']:<11.2f} "
            f"{status}"
        )

    # Metin ve JSON çıktıları kaydet
    results_txt_path = OUTPUT_DIR / "egitim_ve_test_sonuclari.txt"
    results_txt_path.write_text("\n".join(log_lines) + "\n", encoding="utf-8")

    predictions_txt_lines = [
        "MNIST Test Veri Seti - 5 Örnek Tahmin Sonucu",
        "=" * 55,
        f"{'Test İndeksi':<14} {'Gerçek Etiket':<15} {'Tahmin':<10} {'Güven (%)':<12} {'Durum'}",
        "-" * 55,
    ]
    for item in prediction_results:
        status = "Doğru" if item["dogru_mu"] else "Yanlış"
        predictions_txt_lines.append(
            f"{item['test_indeksi']:<14} "
            f"{item['gercek_etiket']:<15} "
            f"{item['tahmin_edilen']:<10} "
            f"%{item['guven_orani_yuzde']:<11.2f} "
            f"{status}"
        )
    (OUTPUT_DIR / "tahmin_sonuclari.txt").write_text("\n".join(predictions_txt_lines) + "\n", encoding="utf-8")

    metrics_payload = {
        "train_shape": list(x_train.shape),
        "test_shape": list(x_test.shape),
        "epochs": epochs,
        "batch_size": batch_size,
        "total_params": int(model.count_params()),
        "history": {
            "accuracy": [round(float(v), 6) for v in history.history["accuracy"]],
            "loss": [round(float(v), 6) for v in history.history["loss"]],
        },
        "test_loss": round(float(test_loss), 6),
        "test_accuracy": round(float(test_accuracy), 6),
        "test_accuracy_percent": round(float(test_accuracy) * 100.0, 2),
        "predictions": prediction_results,
    }
    (OUTPUT_DIR / "metrics.json").write_text(
        json.dumps(metrics_payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print(f"\nTüm sonuçlar '{OUTPUT_DIR}' klasörüne kaydedildi.")


if __name__ == "__main__":
    main()
