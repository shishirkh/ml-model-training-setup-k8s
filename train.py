import os
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

def main():
    # Initialize the process group
    dist.init_process_group(
        backend="nccl",  # Use NCCL for GPU communication
        init_method="env://"  # Read MASTER_ADDR, MASTER_PORT, RANK, WORLD_SIZE from env vars
    )
    

    # Get the rank of the current process
    rank = int(os.environ["RANK"])

    # Set the device for the current process
    torch.cuda.set_device(rank % torch.cuda.device_count())

    # Create a simple model
    model = torch.nn.Linear(10, 1).cuda()
    model = DDP(model)

    # Dummy input and target
    inputs = torch.randn(100, 10).cuda()
    targets = torch.randn(100, 1).cuda()

    # Loss and optimizer
    criterion = torch.nn.MSELoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

    # Create a dataset and use DistributedSampler to split data across nodes
    dataset = torch.utils.data.TensorDataset(inputs, targets)
    sampler = torch.utils.data.distributed.DistributedSampler(dataset, num_replicas=dist.get_world_size(), rank=rank)
    dataloader = torch.utils.data.DataLoader(dataset, sampler=sampler, batch_size=10)

    # Save inputs and targets for evaluation
    if rank == 0:  # Only save from rank 0
        torch.save(inputs, "inputs.pth")
        torch.save(targets, "targets.pth")
        print("Inputs and targets saved as inputs.pth and targets.pth")

    # Log rank and world size for distributed training verification
    print(f"Node rank: {rank}, World size: {dist.get_world_size()}")

    # Training loop with distributed data
    for epoch in range(100):
        sampler.set_epoch(epoch)  # Shuffle data differently for each epoch
        for batch_inputs, batch_targets in dataloader:
            optimizer.zero_grad()
            outputs = model(batch_inputs)
            loss = criterion(outputs, batch_targets)
            loss.backward()
            optimizer.step()
        print(f"Rank {rank}, Epoch {epoch}, Loss: {loss.item()}")

    # Evaluation phase
    print(f"Evaluation phase for rank {rank}")
    model.eval()
    with torch.no_grad():
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        mae = torch.mean(torch.abs(outputs - targets)).item()  # Mean Absolute Error
        if rank == 0:
            print(f"Final Evaluation Loss (MSE): {loss.item()}")
            print(f"Final Evaluation Metric (MAE): {mae}")

    # Save the trained model
    if rank == 0:
        torch.save(model.module.state_dict(), "trained_model.pth")
        print("Model saved as trained_model.pth")

    # Cleanup
    dist.destroy_process_group()

if __name__ == "__main__":
    main()
