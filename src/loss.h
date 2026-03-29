#ifndef LOSS_H
#define LOSS_H

#include <vector>
#include <cmath>
#include <stdexcept>

// ============================================
// Funções de Custo (Loss Functions)
// ============================================
//
// "O que é a loss?"
//
// É um número que diz O QUANTO a rede errou.
// Quanto maior a loss, pior a previsão.
// O objetivo do treinamento é MINIMIZAR esse número.
//
// "Por que preciso da derivada da loss?"
//
// Porque o backpropagation começa justamente aqui.
// A derivada da loss em relação à saída da rede
// (dL/da) é o "pontapé inicial" que dispara toda
// a cadeia de gradientes de volta pelas camadas.
//
// Sem ela, o backprop não tem por onde começar.


// ==========================================================
// MSE — Mean Squared Error (Erro Quadrático Médio)
// ==========================================================
//
// Fórmula:  L = (1/n) * Σ (predito_i - real_i)²
//
// Quando usar: problemas de REGRESSÃO (prever um valor
// contínuo, como temperatura, preço, etc.)
//
// Intuição: é como medir a distância entre o que a rede
// disse e o que deveria dizer, elevada ao quadrado pra
// que erros grandes pesem muito mais que erros pequenos.
//
// Exemplo:
//   Rede previu: [0.8, 0.3]
//   Real:        [1.0, 0.0]
//   Erro por saída: (0.8-1.0)² = 0.04,  (0.3-0.0)² = 0.09
//   MSE = (0.04 + 0.09) / 2 = 0.065

// Calcula o valor da loss MSE dado as previsões e os alvos
inline double mse(
    const std::vector<double>& predicted,
    const std::vector<double>& target
) {
    if (predicted.size() != target.size()) {
        throw std::runtime_error("mse: tamanho das saidas nao bate com os alvos!");
    }

    double soma = 0.0;
    for (size_t i = 0; i < predicted.size(); i++) {
        double diff = predicted[i] - target[i];
        soma += diff * diff;
    }
    return soma / predicted.size();
}

// Derivada da MSE em relação a cada saída predita
//
// dL/d(predito_i) = (2/n) * (predito_i - real_i)
//
// Essa derivada é um VETOR — uma por saída da rede.
// É exatamente isso que entra como "gradiente inicial"
// no backpropagation.
inline std::vector<double> mse_derivative(
    const std::vector<double>& predicted,
    const std::vector<double>& target
) {
    if (predicted.size() != target.size()) {
        throw std::runtime_error("mse_derivative: tamanho das saidas nao bate com os alvos!");
    }

    std::vector<double> grad(predicted.size());
    double n = predicted.size();
    for (size_t i = 0; i < predicted.size(); i++) {
        grad[i] = (2.0 / n) * (predicted[i] - target[i]);
    }
    return grad;
}


// ==========================================================
// BCE — Binary Cross-Entropy (Entropia Cruzada Binária)
// ==========================================================
//
// Fórmula:  L = -(1/n) * Σ [ y_i * ln(p_i) + (1-y_i) * ln(1-p_i) ]
//
// Quando usar: problemas de CLASSIFICAÇÃO BINÁRIA
// (decidir entre duas classes: sim/não, gato/cachorro, etc.)
//
// Intuição: se o rótulo real é 1 e a rede previu 0.99,
// a loss é baixíssima (-ln(0.99) ≈ 0.01). Mas se previu
// 0.01, a loss EXPLODE (-ln(0.01) ≈ 4.6). A cross-entropy
// pune MUITO quando a rede está confiante e errada.
//
// IMPORTANTE: a saída da rede DEVE estar entre (0,1),
// ou seja, use sigmoid na última camada!
//
// Nota: adicionamos um epsilon (1e-15) pra evitar ln(0)
// que daria -infinito e quebraria tudo.

inline double binary_cross_entropy(
    const std::vector<double>& predicted,
    const std::vector<double>& target
) {
    if (predicted.size() != target.size()) {
        throw std::runtime_error("bce: tamanho das saidas nao bate com os alvos!");
    }

    const double eps = 1e-15;  // pra evitar log(0)
    double soma = 0.0;
    for (size_t i = 0; i < predicted.size(); i++) {
        // Garante que p está entre eps e 1-eps
        double p = std::max(eps, std::min(1.0 - eps, predicted[i]));
        double y = target[i];

        soma += -(y * std::log(p) + (1.0 - y) * std::log(1.0 - p));
    }
    return soma / predicted.size();
}

// Derivada da BCE em relação a cada saída predita
//
// dL/dp_i = -(y_i/p_i) + (1-y_i)/(1-p_i)
//         = (p_i - y_i) / (p_i * (1 - p_i))
//
// Perceba: quando a rede erra muito (p longe de y),
// o gradiente é grande → correção forte.
// Quando acerta (p perto de y), gradiente pequeno → pouca correção.
// É exatamente o comportamento que queremos!
inline std::vector<double> binary_cross_entropy_derivative(
    const std::vector<double>& predicted,
    const std::vector<double>& target
) {
    if (predicted.size() != target.size()) {
        throw std::runtime_error("bce_derivative: tamanho das saidas nao bate com os alvos!");
    }

    const double eps = 1e-15;
    std::vector<double> grad(predicted.size());
    double n = predicted.size();
    for (size_t i = 0; i < predicted.size(); i++) {
        double p = std::max(eps, std::min(1.0 - eps, predicted[i]));
        double y = target[i];

        grad[i] = ((p - y) / (p * (1.0 - p))) / n;
    }
    return grad;
}

#endif // LOSS_H
