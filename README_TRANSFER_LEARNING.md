# Transfer Learning: ResNet-18 e MobileNetV2

O código executa dois modelos pré-treinados no ImageNet e compara duas formas de treinamento:

1. `frozen`: congela o extrator de imagens e treina apenas o classificador novo de 10 classes.
2. `partial`: treina o classificador e a parte final do extrator (layer4 na ResNet-18 - os três módulos finais na MobileNetV2).

Isso produz quatro experimentos. A melhor estratégia de cada arquitetura é escolhida pela validação. Só depois o script avalia os dois modelos escolhidos no conjunto de teste.

## Instalação

Abra o terminal na pasta do repositório e instale as dependências:

```powershell
python -m pip install -r requirements.txt
```

O primeiro treino baixa o CIFAR-10 e os pesos ImageNet, então precisa de conexão à internet. A instalação do PyTorch pode variar conforme o Windows e a placa de vídeo; se o comando acima não instalar uma versão compatível, use o seletor oficial de instalação do PyTorch.

## Verificação rápida

```powershell
python -m src.train_transfer --smoke-test
```

Esse modo treina só a ResNet-18 congelada por uma época e dois lotes com dados artificiais e pesos aleatórios. Ele verifica o fluxo sem baixar arquivos, não usa o conjunto de teste e os resultados não valem como resultados finais.

## Execução completa

```powershell
python -m src.train_transfer
```

O script usa as divisões fixas em `results/train_idx.npy` e `results/val_idx.npy`, com redimensionamento para 128 x 128 e normalização ImageNet. Ele cria os arquivos em `results/transfer_learning/`:

- `experiment_summary.csv`: melhor resultado de validação e custo de cada experimento;
- `training_history.csv`: perda e acurácia de treino e validação por época;
- `final_test_results.csv`: resultado no teste da melhor estratégia de cada arquitetura;
- `resnet18_confusion_matrix.csv` e `mobilenet_v2_confusion_matrix.csv`: matrizes de confusão;
- arquivos `*_best.pth`: pesos da melhor época de cada experimento.

Não compare estratégias pelo conjunto de teste. A comparação e a escolha são feitas pela validação; o teste aparece somente no fim.
