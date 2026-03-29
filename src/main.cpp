#include <iostream>
#include <vector>
#include <iomanip>
#include "network.h"

// ============================================
// Teste: Aprendendo o XOR
// ============================================
//
// O XOR é O teste clássico de redes neurais.
//
// Por quê? Porque ele NÃO é linearmente separável.
// Isso significa que um único neurônio (perceptron)
// NUNCA vai conseguir resolver. Você PRECISA de pelo
// menos uma camada oculta. 
//
// Tabela verdade do XOR:
//
//   x₁ | x₂ | saída
//   ---|-----|------
//    0 |  0  |  0
//    0 |  1  |  1
//    1 |  0  |  1
//    1 |  1  |  0
//
// "Só é 1 quando as entradas são DIFERENTES"
//
// Se a nossa rede conseguir aprender isso, significa
// que o forward, backward, loss, ativação — TUDO
// está funcionando corretamente.

int main() {
    std::cout << "========================================" << std::endl;
    std::cout << "  Rede Neural do Zero em C++  " << std::endl;
    std::cout << "  Teste: Aprendendo o XOR" << std::endl;
    std::cout << "========================================" << std::endl;
    std::cout << std::endl;

    // --- Dados de treino ---
    // 4 exemplos, cada um com 2 entradas
    std::vector<std::vector<double>> inputs = {
        {0, 0},
        {0, 1},
        {1, 0},
        {1, 1}
    };

    // Saídas esperadas (1 valor cada)
    std::vector<std::vector<double>> targets = {
        {0},
        {1},
        {1},
        {0}
    };

    // --- Criar a rede ---
    //
    // Topologia: {2, 4, 1}
    //   - 2 entradas (x₁ e x₂)
    //   - 4 neurônios na camada oculta
    //   - 1 neurônio na saída
    //
    // Visualmente:
    //
    //   x₁ ──┐
    //        ├──→ [N] [N] [N] [N] ──→ [N] → ŷ
    //   x₂ ──┘    (camada oculta)     (saída)
    //
    // Learning rate = 0.5 (um bom valor pro XOR)
    // Ativação: sigmoid em todas as camadas
    // Loss: MSE

    auto net = create_network(
        {2, 4, 1},   // topologia
        0.5,          // learning rate
        sigmoid, sigmoid_derivative,  // ativação das camadas ocultas
        sigmoid, sigmoid_derivative,  // ativação da camada de saída
        mse, mse_derivative           // função de custo
    );

    std::cout << "Rede criada: 2 entradas -> 4 ocultos -> 1 saida" << std::endl;
    std::cout << "Learning rate: 0.5" << std::endl;
    std::cout << "Ativacao: Sigmoid" << std::endl;
    std::cout << "Loss: MSE" << std::endl;
    std::cout << std::endl;

    // --- Treinar ---
    std::cout << "--- Treinando... ---" << std::endl;
    std::cout << std::endl;

    net.train(inputs, targets, 10000, 1000);

    // --- Testar ---
    std::cout << std::endl;
    std::cout << "--- Resultados apos o treino ---" << std::endl;
    std::cout << std::endl;

    // Configura a precisão decimal pra ficar bonito
    std::cout << std::fixed << std::setprecision(4);

    std::cout << "  x1  |  x2  | esperado | previsto " << std::endl;
    std::cout << "------|------|----------|----------" << std::endl;

    for (size_t i = 0; i < inputs.size(); i++) {
        auto resultado = net.predict(inputs[i]);

        std::cout << "  " << inputs[i][0]
                  << "   |  " << inputs[i][1]
                  << "   |   " << targets[i][0]
                  << "      |  " << resultado[0]
                  << std::endl;
    }

    std::cout << std::endl;

    // --- Avaliação ---
    // Se a rede aprendeu direito:
    //   - (0,0) e (1,1) devem dar valores PRÓXIMOS DE 0
    //   - (0,1) e (1,0) devem dar valores PRÓXIMOS DE 1
    //
    // Não espere exatamente 0 e 1 — a sigmoid nunca
    // chega nesses extremos. Valores como 0.05 e 0.95
    // já são excelentes!

    std::cout << "Se os valores previstos estao proximos dos" << std::endl;
    std::cout << "esperados (< 0.1 ou > 0.9), a rede aprendeu!" << std::endl;
    std::cout << std::endl;

    return 0;
}
