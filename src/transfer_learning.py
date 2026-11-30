import torch.nn as nn
from torchvision import models


ARCHITECTURES = ("resnet18", "mobilenet_v2")
STRATEGIES = ("frozen", "partial")


def build_model(architecture, strategy, num_classes=10, pretrained=True):
    # cria o modelo e informa quais partes ficam em modo avaliação
        #frozen: treina só o classificador novo
        #partial: treina o classificador e o último estágio de características (layer4 na ResNet - os três módulos finais de features na MobileNetV2).

    if architecture not in ARCHITECTURES:
        raise ValueError(f"Arquitetura desconhecida: {architecture}")
    if strategy not in STRATEGIES:
        raise ValueError(f"Estratégia desconhecida: {strategy}")

    if architecture == "resnet18":
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        model = models.resnet18(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        head = model.fc
        final_block = model.layer4
        frozen_modules = [
            model.conv1,
            model.bn1,
            model.layer1,
            model.layer2,
            model.layer3,
        ]
        if strategy == "frozen":
            frozen_modules.append(model.layer4)

    else:
        weights = models.MobileNet_V2_Weights.DEFAULT if pretrained else None
        model = models.mobilenet_v2(weights=weights)
        old_head = model.classifier[1]
        model.classifier[1] = nn.Linear(old_head.in_features, num_classes)
        head = model.classifier
        final_block = model.features[-3:]
        frozen_modules = list(model.features[:-3])
        if strategy == "frozen":
            frozen_modules.append(final_block)

    # primeiro congela tudo; depois libera somente o que o experimento pede
    for parameter in model.parameters():
        parameter.requires_grad = False
    for parameter in head.parameters():
        parameter.requires_grad = True
    if strategy == "partial":
        for parameter in final_block.parameters():
            parameter.requires_grad = True

    # os módulos congelados também ficam em eval para não atualizar BatchNorm
    model._transfer_frozen_modules = frozen_modules
    return model


def set_training_mode(model):
    # ativa treino só nas partes liberadas; preserva as partes congeladas
    model.train()
    for module in model._transfer_frozen_modules:
        module.eval()


def count_trainable_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def count_total_parameters(model):
    return sum(p.numel() for p in model.parameters())
