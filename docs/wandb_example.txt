# need to pip install wandb
# wandb login + API KEY that needs to be generated. 
#import wandb
# this on the beginning of the training script:
import wandb

run = wandb.init(
    project="sign-language-transfer",
    name="imagenet_baseline",
    config={
        "model": "ResNet50",
        "pretraining": "ImageNet",
        "learning_rate": 1e-4,
        "batch_size": 64,
        "epochs": 20,
        "source_dataset": "ASL-HG",
        "target_dataset": "ArASL",
    }
)

#This creates a new experiment and records its configuration.
#The config IMPORTANT, later you can see which settings produced each result.

#after each epoch:
for epoch in range(num_epochs):

    train_loss, train_acc = train_one_epoch(
        model, train_loader, optimizer
    )

    val_loss, val_acc = evaluate(
        model, val_loader
    )

    wandb.log({
        "epoch": epoch,
        "train_loss": train_loss,
        "train_accuracy": train_acc,
        "val_loss": val_loss,
        "val_accuracy": val_acc,
    })

# W&B creates automatically charts for these values. --> Look at https://forge.coreweave.com/wandb/AML_-_project 
# You can see whether your model is learning, whether validation accuracy is improving, and whether the model is overfitting.

# at the end:
wandb.finish()