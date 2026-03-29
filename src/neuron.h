#ifndef NEURON_H
#define NEURON_H

#include <vector>
#include <random>
#include <functional>
#include "activations.h"

// ============================================
// Classe Neuron (Neurônio)
// ============================================
//
// Um neurônio faz:
//   1. Combinação linear:  z = w₁·x₁ + w₂·x₂ + ... + wₙ·xₙ + b
//   2. Ativação:           a = f(z)
//
// Onde:
//   w = vetor de pesos (um peso por entrada)
//   b = bias (viés)
//   f = função de ativação (sigmoid, relu, tanh...)

struct Neuron {
    std::vector<double> weights;  // pesos: um para cada entrada
    double bias;                   // viés (bias)

    // Ponteiros para a função de ativação e sua derivada.
    // Isso permite trocar a ativação facilmente.
    std::function<double(double)> activation;
    std::function<double(double)> activation_deriv;

    // Valores salvos durante o forward (necessários para o backprop)
    double z_cache;  // valor linear antes da ativação
    double a_cache;  // valor depois da ativação

    // --- Forward Pass ---
    // Calcula a saída do neurônio para uma entrada x
    //
    //   z = Σ(wᵢ · xᵢ) + b
    //   a = f(z)
    //
    double forward(const std::vector<double>& inputs) {
        z_cache = bias;
        for (size_t i = 0; i < weights.size(); i++) {
            z_cache += weights[i] * inputs[i];
        }
        a_cache = activation(z_cache);
        return a_cache;
    }
};

// ============================================
// Funções que criam neurônios
// ============================================
//
// "Por que não simplesmente fazer Neuron n; e sair usando?"
//
// Porque os pesos iniciais IMPORTAM MUITO. Se todos começarem
// em zero, todos os neurônios fazem a mesma coisa e a rede
// nunca aprende (é como ter 1 neurônio só, não importa quantos
// você coloque). Se forem muito grandes, os gradientes explodem
// e o treino diverge.
//
// Então precisamos de uma forma cuidadosa de inicializar.

// ---------------------------------------------------------
// Gerador de números aleatórios
// ---------------------------------------------------------
// Usamos uma seed fixa (42) pra que toda vez que rodar
// o programa, os resultados sejam iguais. Isso é essencial
// pra debugar: se algo dá errado, você consegue reproduzir.
//
// Quando tudo estiver funcionando, você pode trocar por
// uma seed aleatória de verdade (ex: baseada no relógio).
inline std::mt19937& get_rng() {
    static std::mt19937 rng(42);
    return rng;
}

// ---------------------------------------------------------
// Cria um único neurônio
// ---------------------------------------------------------
// Recebe:
//   - num_inputs: quantas entradas esse neurônio recebe
//                 (= quantos pesos ele precisa ter)
//   - act:        qual função de ativação usar
//   - act_deriv:  a derivada dessa ativação (pro backprop)
//
// Sobre a inicialização dos pesos:
//   Usamos a "Inicialização Xavier" (Glorot, 2010).
//   A ideia é simples: se o neurônio tem N entradas, cada
//   peso é sorteado de uma distribuição normal com
//   desvio padrão = sqrt(1/N).
//
//   Por quê? Pense assim: o neurônio soma N termos (w*x).
//   Se cada w for "grande", a soma fica enorme e a sigmoid
//   satura (derivada ~0, rede para de aprender).
//   Se cada w for "pequeno demais", o sinal some.
//   Xavier encontra o equilíbrio: quanto mais entradas,
//   menor cada peso individual precisa ser.
//
inline Neuron create_neuron(
    int num_inputs,
    std::function<double(double)> act = sigmoid,
    std::function<double(double)> act_deriv = sigmoid_derivative
) {
    Neuron n;

    // Distribuição normal: média 0, desvio = sqrt(1/N)
    double desvio = std::sqrt(1.0 / num_inputs);
    std::normal_distribution<double> dist(0.0, desvio);

    // Sorteia um peso pra cada entrada
    n.weights.resize(num_inputs);
    for (int i = 0; i < num_inputs; i++) {
        n.weights[i] = dist(get_rng());
    }

    // O bias começa em zero — ele vai se ajustar durante o treino
    n.bias = 0.0;

    // Guarda qual ativação esse neurônio usa
    n.activation = act;
    n.activation_deriv = act_deriv;

    // Inicializa os caches (vão ser preenchidos no forward)
    n.z_cache = 0.0;
    n.a_cache = 0.0;

    return n;
}

// ---------------------------------------------------------
// Cria vários neurônios de uma vez
// ---------------------------------------------------------
// Isso é basicamente montar uma "camada" da rede.
// Exemplo: create_neurons(4, 3) cria 4 neurônios,
// cada um com 3 entradas. Essa seria uma camada de
// 4 neurônios conectada a uma camada anterior com 3 saídas.
//
// Todos os neurônios da mesma camada usam a mesma
// função de ativação (isso é o padrão na prática).
inline std::vector<Neuron> create_neurons(
    int count,
    int num_inputs,
    std::function<double(double)> act = sigmoid,
    std::function<double(double)> act_deriv = sigmoid_derivative
) {
    std::vector<Neuron> neurons;
    neurons.reserve(count);
    for (int i = 0; i < count; i++) {
        neurons.push_back(create_neuron(num_inputs, act, act_deriv));
    }
    return neurons;
}

#endif // NEURON_H
