#ifndef ACTIVATIONS_H
#define ACTIVATIONS_H

#include <cmath>
#include <algorithm>

// ============================================
// Funções de Ativação e suas Derivadas
// ============================================
//
// Cada função de ativação transforma a saída linear
// de um neurônio (z = w·x + b) em uma saída não-linear.
//
// A derivada é essencial para o backpropagation:
// ela diz "quanto a saída muda se eu mudar z um pouquinho".

// --- Sigmoid ---
// Mapeia qualquer valor real para o intervalo (0, 1)
// Fórmula: σ(z) = 1 / (1 + e^(-z))
inline double sigmoid(double z) {
    return 1.0 / (1.0 + std::exp(-z));
}

// Derivada da sigmoid: σ'(z) = σ(z) · (1 - σ(z))
// Nota: recebe z (não o valor já ativado)
inline double sigmoid_derivative(double z) {
    double s = sigmoid(z);
    return s * (1.0 - s);
}

// --- Tanh (Tangente Hiperbólica) ---
// Mapeia para o intervalo (-1, 1)
// Vantagem sobre sigmoid: saída centrada em zero
// Fórmula: tanh(z) = (e^z - e^(-z)) / (e^z + e^(-z))
inline double tanh_act(double z) {
    return std::tanh(z);
}

// Derivada da tanh: tanh'(z) = 1 - tanh²(z)
inline double tanh_derivative(double z) {
    double t = std::tanh(z);
    return 1.0 - t * t;
}

// --- ReLU (Rectified Linear Unit) ---
// Mapeia para [0, +∞): se positivo mantém, se negativo zera
// Fórmula: ReLU(z) = max(0, z)
// É a mais usada em redes profundas (treina mais rápido)
inline double relu(double z) {
    return std::max(0.0, z);
}

// Derivada da ReLU:
// 1 se z > 0, 0 se z <= 0
// (tecnicamente indefinida em z=0, mas usamos 0 por convenção)
inline double relu_derivative(double z) {
    return z > 0.0 ? 1.0 : 0.0;
}

#endif // ACTIVATIONS_H
