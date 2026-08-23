with Ada.Command_Line; use Ada.Command_Line;
with Ada.Float_Text_IO; use Ada.Float_Text_IO;
with Ada.Text_IO; use Ada.Text_IO;

with Torch; use Torch;
with Torch.Datasets; use Torch.Datasets;
with Torch.Datasets.Loaders; use Torch.Datasets.Loaders;
with Torch.Datasets.MNIST; use Torch.Datasets.MNIST;
with Torch.Images; use Torch.Images;
with Torch.Models.DCGAN_MNIST;
with Torch.NN; use Torch.NN;
with Torch.Optim; use Torch.Optim;
with Torch.Tensor_Wrappers; use Torch.Tensor_Wrappers;

procedure DCGAN_MNIST is
   Data_Dir : constant String :=
     (if Argument_Count >= 1 then Argument (1) else "data");
   Generator_Path : constant String :=
     (if Argument_Count >= 2 then Argument (2) else "dcgan-generator.pt");
   Discriminator_Path : constant String :=
     (if Argument_Count >= 3 then Argument (3)
      else "dcgan-discriminator.pt");
   Preview_Path : constant String :=
     (if Argument_Count >= 4 then Argument (4) else "dcgan-preview.png");
   Epochs : constant Positive :=
     (if Argument_Count >= 5 then Positive'Value (Argument (5)) else 1);
   Max_Batches : constant Natural :=
     (if Argument_Count >= 6 then Natural'Value (Argument (6)) else 0);

   Batch_Size : constant Int64_T := 64;
   Preview_Count : constant Int64_T := 16;
begin
   Manual_Seed (1);

   declare
      Generator : Torch.Models.DCGAN_MNIST.Generator_Type;
      Discriminator : Torch.Models.DCGAN_MNIST.Discriminator_Type;
      Train_Set : Dataset := Make_Stacked
        (Make_Normalised (Make_MNIST (Data_Dir, Train), 0.5, 0.5));
      Train_Loader : Data_Loader_Type :=
        Make_Data_Loader (Train_Set, Batch_Size, Random);
      Generator_Adam : Adam_Type := Make_Adam_Optimiser
        (Generator.Parameters, Learning_Rate => 0.0002, Beta_1 => 0.5);
      Discriminator_Adam : Adam_Type := Make_Adam_Optimiser
        (Discriminator.Parameters, Learning_Rate => 0.0002, Beta_1 => 0.5);
      Fixed_Noise : Tensor := Randn
        ((Preview_Count, Torch.Models.DCGAN_MNIST.Latent_Size, 1, 1));
   begin
      for Epoch in 1 .. Epochs loop
         Generator.Train;
         Discriminator.Train;

         declare
            Batch_Index : Natural := 0;
         begin
            for Batch of Train_Loader loop
               exit when Max_Batches > 0 and then Batch_Index >= Max_Batches;
               declare
                  Real_Images : Tensor := Batch.Data;
                  Current_Batch : constant Int64_T := Real_Images.Size (0);
                  Real_Labels : Tensor := Ones ((Current_Batch, 1));
                  Fake_Labels : Tensor := Zeros ((Current_Batch, 1));
                  Noise : Tensor := Randn
                    ((Current_Batch,
                      Torch.Models.DCGAN_MNIST.Latent_Size, 1, 1));
                  Fake_Images : Tensor := Generator.Forward (Noise);
                  Real_Loss : Tensor;
                  Fake_Loss : Tensor;
                  Discriminator_Loss : Tensor;
                  Generator_Loss : Tensor;
               begin
                  Discriminator_Adam.Zero_Grad;
                  Real_Loss := Bce_Loss
                    (Discriminator.Forward (Real_Images), Real_Labels);
                  Fake_Loss := Bce_Loss
                    (Discriminator.Forward (Fake_Images.Detach), Fake_Labels);
                  Discriminator_Loss := Real_Loss + Fake_Loss;
                  Discriminator_Loss.Backward;
                  Discriminator_Adam.Step;

                  Generator_Adam.Zero_Grad;
                  Fake_Images := Generator.Forward (Noise);
                  Generator_Loss := Bce_Loss
                    (Discriminator.Forward (Fake_Images), Real_Labels);
                  Generator_Loss.Backward;
                  Generator_Adam.Step;

                  if Batch_Index mod 100 = 0 then
                     Put ("Epoch" & Epoch'Image & ", batch" &
                            Batch_Index'Image &
                            ", discriminator loss: ");
                     Put (Discriminator_Loss.Scalar, 1, 5, 0);
                     Put (", generator loss: ");
                     Put (Generator_Loss.Scalar, 1, 5, 0);
                     New_Line;
                  end if;
               end;
               Batch_Index := Batch_Index + 1;
            end loop;
            Put_Line
              ("Completed epoch" & Epoch'Image & " using" &
               Batch_Index'Image & " batches.");
         end;

         Generator.Eval;
         declare
            Guard : No_Grad_Guard;
            Preview : Tensor := Generator.Forward (Fixed_Noise);
         begin
            Save_Grayscale_Grid (Preview, Preview_Path, Columns => 4);
         end;
         Generator.Save (Generator_Path);
         Discriminator.Save (Discriminator_Path);
         Put_Line ("Saved preview image to " & Preview_Path);
         Put_Line ("Saved generator to " & Generator_Path);
         Put_Line ("Saved discriminator to " & Discriminator_Path);
      end loop;
   end;
end DCGAN_MNIST;
