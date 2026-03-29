#ifndef NETWORK_H
#define NETWORK_H

#include <vector>
#include <iostream>
#include <functional>
#include "layer.h"
#include "loss.h"

// ============================================
// Classe Network (Rede Neural)
// ============================================
//
// A Network é simplesmente uma FILA DE CAMADAS.
// Os dados entram pela primeira, passam por cada uma,
// e saem pela última.
//
//   entrada → [Camada 1] → [Camada 2] → ... → [Camada N] → saída
//              (oculta)     (oculta)            (saída)
//
// "Aprendizado profundo" (deep learning) é literalmente
// ter MUITAS camadas empilhadas. Com 2-3 camadas já dá
// pra resolver problemas não-lineares como o XOR.
//
// O treinamento repete esse ciclo milhares de vezes:
//
//   1. Forward:  passa os dados pela rede
//   2. Loss:     mede o quanto errou
//   3. Backward: calcula a culpa de cada peso
//   4. Update:   ajusta os pesos (feito dentro do backward)
//   5. Repete... até a loss ficar pequena

struct Network {

    std::vector<Layer> layers;

    // Ponteiros pra função de loss e sua derivada.
    // Permitem trocar entre MSE, BCE, etc. facilmente.
    std::function<double(const std::vector<double>&, const std::vector<double>&)> loss_fn;
    std::function<std::vector<double>(const std::vector<double>&, const std::vector<double>&)> loss_deriv_fn;

    // Taxa de aprendizado (learning rate, η)
    double learning_rate;

    // ---------------------------------------------------------
    // Forward Pass completo
    // ---------------------------------------------------------
    // Os dados passam por TODAS as camadas em sequência.
    // A saída de uma camada vira a entrada da próxima.
    //
    //   x → [Camada 0] → a₀ → [Camada 1] → a₁ → ... → resultado
    //
    std::vector<double> forward(const std::vector<double>& input) {
        std::vector<double> current = input;
        for (size_t i = 0; i < layers.size(); i++) {
            current = layers[i].forward(current);
        }
        return current;
    }

    // ---------------------------------------------------------
    // Backward Pass completo
    // ---------------------------------------------------------
    // O gradiente flui de TRÁS PRA FRENTE por todas as camadas.
    //
    //   [Camada 0] ← [Camada 1] ← ... ← [Camada N] ← gradiente da loss
    //
    // Cada camada:
    //   1. Usa o gradiente que recebeu pra atualizar seus pesos
    //   2. Calcula o gradiente pra passar pra camada anterior
    //
    void backward(const std::vector<double>& d_loss) {
        std::vector<double> grad = d_loss;

        // Percorre as camadas de trás pra frente
        // (por isso se chama BACK-propagation!)
        for (int i = layers.size() - 1; i >= 0; i--) {
            grad = layers[i].backward(grad, learning_rate);
        }
    }

    // ---------------------------------------------------------
    // Treinar com UM exemplo
    // ---------------------------------------------------------
    // Um "passo" do treinamento:
    //   1. Forward: calcula a previsão
    //   2. Loss: mede o erro
    //   3. Backward: ajusta os pesos
    //
    // Retorna o valor da loss (pra você acompanhar se tá descendo)
    //
    double train_step(
        const std::vector<double>& input,
        const std::vector<double>& target
    ) {
        // 1. Forward — a rede faz sua previsão
        std::vector<double> output = forward(input);

        // 2. Loss — medimos o erro
        double loss_value = loss_fn(output, target);

        // 3. Gradiente da loss — o "pontapé inicial" do backprop
        //    "Em que direção e quanto cada saída precisa mudar?"
        std::vector<double> d_loss = loss_deriv_fn(output, target);

        // 4. Backward — propaga o erro e ajusta os pesos
        backward(d_loss);

        return loss_value;
    }

    // ---------------------------------------------------------
    // Treinar com TODOS os exemplos (uma época)
    // ---------------------------------------------------------
    // Uma "época" = passar por TODOS os dados de treino uma vez.
    // Normalmente treinamos por muitas épocas (100, 1000, 10000...)
    // até a loss convergir.
    //
    // Parâmetros:
    //   - inputs:  vetor de exemplos de entrada
    //   - targets: vetor de saídas esperadas (na mesma ordem)
    //   - epochs:  quantas vezes repetir todo o dataset
    //   - print_every: a cada quantas épocas imprimir a loss
    //                  (pra não poluir o terminal)
    //
    void train(
        const std::vector<std::vector<double>>& inputs,
        const std::vector<std::vector<double>>& targets,
        int epochs,
        int print_every = 100
    ) {
        for (int epoch = 0; epoch < epochs; epoch++) {
            double total_loss = 0.0;

            // Passa por cada exemplo do dataset
            for (size_t i = 0; i < inputs.size(); i++) {
                total_loss += train_step(inputs[i], targets[i]);
            }

            // Loss média desta época
            double avg_loss = total_loss / inputs.size();

            // Mostra o progresso de vez em quando
            if ((epoch + 1) % print_every == 0 || epoch == 0) {
                std::cout << "Epoca " << (epoch + 1)
                          << "/" << epochs
                          << " | Loss: " << avg_loss
                          << std::endl;
            }
        }
    }

    // ---------------------------------------------------------
    // Predição (usar a rede depois de treinada)
    // ---------------------------------------------------------
    // Depois que a rede aprendeu, você usa predict() pra
    // obter a previsão sem alterar nada (sem backward).
    //
    std::vector<double> predict(const std::vector<double>& input) {
        return forward(input);
    }
};

// ============================================================
// Função pra criar a rede de forma prática
// ============================================================
//
// Recebe uma "topologia": um vetor descrevendo o tamanho
// de cada camada. Exemplo:
//
//   create_network({2, 4, 1}, ...)
//
//   Isso cria:
//     - Camada 0: 4 neurônios, cada um com 2 entradas
//     - Camada 1: 1 neurônio, com 4 entradas
//
//   Visualmente:
//
//     x₁ ──┐
//           ├─→ [4 neurônios ocultos] ──→ [1 neurônio saída] → ŷ
//     x₂ ──┘
//
//   O primeiro número (2) NÃO cria uma camada — ele só
//   diz quantas entradas a rede recebe. Os neurônios de
//   verdade começam a partir do segundo número.
//
// Parâmetros:
//   - topology: vetor com o tamanho de cada "nível"
//   - lr: taxa de aprendizado
//   - act/act_deriv: ativação das camadas ocultas
//   - out_act/out_deriv: ativação da camada de saída
//     (geralmente diferente! Ex: sigmoid pra classificação)
//   - loss/loss_d: função de custo a usar
//
inline Network create_network(
    const std::vector<int>& topology,
    double lr = 0.1,
    std::function<double(double)> act = sigmoid,
    std::function<double(double)> act_deriv = sigmoid_derivative,
    std::function<double(double)> out_act = sigmoid,
    std::function<double(double)> out_deriv = sigmoid_derivative,
    std::function<double(const std::vector<double>&, const std::vector<double>&)> loss = mse,
    std::function<std::vector<double>(const std::vector<double>&, const std::vector<double>&)> loss_d = mse_derivative
) {
    Network net;
    net.learning_rate = lr;
    net.loss_fn = loss;
    net.loss_deriv_fn = loss_d;

    // Cria as camadas: topology[i] neurônios, cada um com topology[i-1] entradas
    for (size_t i = 1; i < topology.size(); i++) {
        bool is_output = (i == topology.size() - 1);

        // A última camada pode ter uma ativação diferente
        // Ex: ocultas com ReLU, saída com sigmoid
        if (is_output) {
            net.layers.push_back(create_layer(topology[i], topology[i - 1], out_act, out_deriv));
        } else {
            net.layers.push_back(create_layer(topology[i], topology[i - 1], act, act_deriv));
        }
    }

    return net;
}

#endif // NETWORK_H
