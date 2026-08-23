with Ada.Command_Line; use Ada.Command_Line;

with Torch;                use Torch;
with Torch.Datasets;       use Torch.Datasets;
with Torch.Datasets.MNIST; use Torch.Datasets.MNIST;
with Torch.Models.MNIST;
with Torch.Training;       use Torch.Training;

procedure Fashion_MNIST is
   Data_Dir : constant String :=
     (if Argument_Count >= 1 then Argument (1) else "data/fashion");
   Model_Path : constant String :=
     (if Argument_Count >= 2 then Argument (2) else "fashion-mnist-model.pt");
   Epochs : constant Positive :=
     (if Argument_Count >= 3 then Positive'Value (Argument (3)) else 10);

   Net : Torch.Models.MNIST.Net_Type;
   Train_Set : Dataset :=
     Make_Stacked
       (Make_Normalised (Make_MNIST (Data_Dir, Train), 0.2860, 0.3530));
   Test_Set : Dataset :=
     Make_Stacked
       (Make_Normalised (Make_MNIST (Data_Dir, Test), 0.2860, 0.3530));
begin
   Manual_Seed (1);
   Fit_Classifier (Net, Train_Set, Test_Set, Model_Path, Epochs);
end Fashion_MNIST;
