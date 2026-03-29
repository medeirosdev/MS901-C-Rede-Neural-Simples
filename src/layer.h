#ifndef LAYER_H
#define LAYER_H

#include <vector>
#include "neuron.h"

// ============================================
// Classe Layer (Camada)
// ============================================
//
// Uma camada é um grupo de neurônios que:
//   - Recebem TODOS as mesmas entradas (fully connected)
//   - Cada um produz UMA saída
//   - Juntos, produzem um VETOR de saídas
//
// Exemplo visual (camada com 3 neurônios, 2 entradas):
//
//         x₁ ──┬──→ [Neurônio 0] → a₀
//              │
//         x₂ ──┼──→ [Neurônio 1] → a₁
//              │
//              └──→ [Neurônio 2] → a₂
//
// Cada neurônio tem seus PRÓPRIOS pesos, mas todos
// olham para as mesmas entradas x₁ e x₂.

struct Layer {

    std::vector<Neuron> neurons;

    // Guardamos as entradas que chegaram no forward.
    // O backward PRECISA delas pra calcular dL/dw.
    // (Lembra? dL/dw = δ * entrada)
    std::vector<double> inputs_cache;

    // ---------------------------------------------------------
    // Forward Pass (ida)
    // ---------------------------------------------------------
    // Recebe um vetor de entradas, cada neurônio calcula
    // sua saída, e retornamos o vetor de todas as saídas.
    //
    // É como passar uma informação pela camada:
    //   entrada → [camada] → saída
    //
    std::vector<double> forward(const std::vector<double>& inputs) {
        // Salva as entradas pra usar no backward depois
        inputs_cache = inputs;

        // Cada neurônio processa as entradas e gera uma saída
        std::vector<double> outputs(neurons.size());
        for (size_t i = 0; i < neurons.size(); i++) {
            outputs[i] = neurons[i].forward(inputs);
        }
        return outputs;
    }

    // ---------------------------------------------------------
    // Backward Pass (volta) — O CORAÇÃO do aprendizado
    // ---------------------------------------------------------
    //
    // Aqui acontece a mágica. Vou explicar passo a passo.
    //
    // RECEBE: d_output — um vetor com o gradiente da loss
    //         em relação a CADA SAÍDA desta camada.
    //         (veio da camada seguinte ou da loss diretamente)
    //
    // RETORNA: d_input — o gradiente da loss em relação
    //          a CADA ENTRADA desta camada.
    //          (vai ser passado pra camada anterior)
    //
    // O QUE FAZ POR DENTRO (pra cada neurônio j):
    //
    //   1. Calcula o "delta" local:
    //      δⱼ = d_output[j] * f'(zⱼ)
    //
    //      "Quanto a loss muda quando z do neurônio j muda"
    //      → d_output[j] diz quanto a loss é sensível à saída desse neurônio
    //      → f'(zⱼ) diz quanto a ativação amplifica ou amortece essa sensibilidade
    //
    //   2. Calcula o gradiente de cada peso:
    //      dL/dwⱼᵢ = δⱼ * entradaᵢ
    //
    //      "Se a entrada era grande e o delta é grande,
    //       esse peso teve muita culpa no erro"
    //
    //   3. Calcula o gradiente do bias:
    //      dL/dbⱼ = δⱼ
    //
    //      O bias é como um peso cuja entrada é sempre 1,
    //      então o gradiente é só o delta.
    //
    //   4. Acumula o gradiente pra passar pra camada anterior:
    //      dL/dxᵢ += δⱼ * wⱼᵢ
    //
    //      Cada entrada xᵢ influenciou TODOS os neurônios,
    //      então somamos a contribuição de cada um.
    //
    // learning_rate (η): o "tamanho do passo" na descida do gradiente.
    //   - Muito grande → a rede oscila e não converge
    //   - Muito pequeno → demora uma eternidade
    //   - Valor típico: 0.01 a 0.1
    //
    std::vector<double> backward(
        const std::vector<double>& d_output,
        double learning_rate
    ) {
        // Vetor pra acumular o gradiente que vamos passar pra camada anterior.
        // Começa zerado — cada neurônio vai somando sua contribuição.
        int num_inputs = inputs_cache.size();
        std::vector<double> d_input(num_inputs, 0.0);

        // Para cada neurônio desta camada...
        for (size_t j = 0; j < neurons.size(); j++) {
            Neuron& nj = neurons[j];

            // ---- Passo 1: Delta local ----
            // δⱼ = (gradiente que veio) × (derivada da ativação)
            //
            // Por que multiplicar pela derivada?
            // Porque a ativação "distorce" o sinal z → a = f(z).
            // Se f' é grande, z teve muito efeito na saída.
            // Se f' é pequeno (ex: sigmoid saturada), z quase
            // não afetou a saída → pouco para corrigir.
            double delta = d_output[j] * nj.activation_deriv(nj.z_cache);

            // ---- Passo 2 e 3: Atualiza pesos e bias ----
            // Regra: w_novo = w_velho - η * (dL/dw)
            //
            // O sinal de menos é porque queremos DESCER o gradiente
            // (ir na direção que DIMINUI a loss, não que aumenta).
            for (int i = 0; i < num_inputs; i++) {
                // dL/dwⱼᵢ = δⱼ * entradaᵢ
                double dw = delta * inputs_cache[i];

                // Atualiza o peso: desce o gradiente
                nj.weights[i] -= learning_rate * dw;

                // ---- Passo 4: Acumula gradiente pra trás ----
                // Cada neurônio "puxa" as entradas na proporção dos seus pesos
                d_input[i] += delta * nj.weights[i];
            }

            // Atualiza o bias (dL/db = δ)
            nj.bias -= learning_rate * delta;
        }

        // Retorna o gradiente pra camada anterior continuar o backprop
        return d_input;
    }
};

// ---------------------------------------------------------
// Função pra criar uma camada facilmente
// ---------------------------------------------------------
// Parâmetros:
//   - num_neurons:  quantos neurônios nessa camada
//   - num_inputs:   quantas entradas cada neurônio recebe
//                   (= número de neurônios da camada ANTERIOR)
//   - act/act_deriv: ativação a usar
//
// Exemplo:
//   auto hidden = create_layer(4, 2, relu, relu_derivative);
//   → camada com 4 neurônios, cada um recebendo 2 entradas
//
inline Layer create_layer(
    int num_neurons,
    int num_inputs,
    std::function<double(double)> act = sigmoid,
    std::function<double(double)> act_deriv = sigmoid_derivative
) {
    Layer layer;
    layer.neurons = create_neurons(num_neurons, num_inputs, act, act_deriv);
    return layer;
}

#endif // LAYER_H
