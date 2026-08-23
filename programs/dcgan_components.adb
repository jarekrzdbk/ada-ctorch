with Ada.Float_Text_IO; use Ada.Float_Text_IO;
with Ada.Text_IO;       use Ada.Text_IO;

with Torch;                 use Torch;
with Torch.NN;              use Torch.NN;
with Torch.Optim;           use Torch.Optim;
with Torch.Tensor_Wrappers; use Torch.Tensor_Wrappers;

procedure DCGAN_Components is
   Batch_Size  : constant Int64_T := 4;
   Latent_Size : constant Int64_T := 8;

   type Generator_Type is new Module with record
      Grow_1 : Conv_Transpose2d := Make_Conv_Transpose2d
        (Latent_Size, 16, Kernel_Size => 4, Bias => False);
      Norm_1 : Batch_Norm2d := Make_Batch_Norm2d (16);
      Grow_2 : Conv_Transpose2d := Make_Conv_Transpose2d
        (16, 1, Kernel_Size => 4, Stride => 2, Padding => 1,
         Bias => False);
   end record;

   overriding procedure Initialize (N : in out Generator_Type);
   overriding function Forward
     (Self : in out Generator_Type; X : Tensor) return Tensor;

   overriding procedure Initialize (N : in out Generator_Type) is
   begin
      Initialize (Module (N));
      N.Register_Module ("Grow1", N.Grow_1);
      N.Register_Module ("Norm1", N.Norm_1);
      N.Register_Module ("Grow2", N.Grow_2);
   end Initialize;

   overriding function Forward
     (Self : in out Generator_Type; X : Tensor) return Tensor
   is
      Y : Tensor := Self.Grow_1.Forward (X);
   begin
      Y := Relu (Self.Norm_1.Forward (Y));
      return Tanh (Self.Grow_2.Forward (Y));
   end Forward;

   type Discriminator_Type is new Module with record
      Conv_1 : Conv2d := Make_Conv2d
        (Make_Conv2d_Options
           (1, 8, Kernel_Size => 4, Stride => 2, Padding => 1,
            Bias => False));
      Conv_2 : Conv2d := Make_Conv2d
        (Make_Conv2d_Options
           (8, 1, Kernel_Size => 4, Bias => False));
   end record;

   overriding procedure Initialize (N : in out Discriminator_Type);
   overriding function Forward
     (Self : in out Discriminator_Type; X : Tensor) return Tensor;

   overriding procedure Initialize (N : in out Discriminator_Type) is
   begin
      Initialize (Module (N));
      N.Register_Module ("Conv1", N.Conv_1);
      N.Register_Module ("Conv2", N.Conv_2);
   end Initialize;

   overriding function Forward
     (Self : in out Discriminator_Type; X : Tensor) return Tensor
   is
      Y : Tensor := Leaky_Relu (Self.Conv_1.Forward (X), 0.2);
   begin
      Y := Sigmoid (Self.Conv_2.Forward (Y));
      return Y.View ((-1, 1));
   end Forward;

   Generator : Generator_Type;
   Discriminator : Discriminator_Type;
   Generator_Adam : Adam_Type := Make_Adam_Optimiser
     (Generator.Parameters, Learning_Rate => 0.002, Beta_1 => 0.5);
   Discriminator_Adam : Adam_Type := Make_Adam_Optimiser
     (Discriminator.Parameters, Learning_Rate => 0.002, Beta_1 => 0.5);

   Real_Labels : Tensor := Ones ((Batch_Size, 1));
   Fake_Labels : Tensor := Zeros ((Batch_Size, 1));
begin
   Manual_Seed (1);

   for Step_Number in 1 .. 5 loop
      declare
         Noise : Tensor := Randn ((Batch_Size, Latent_Size, 1, 1));
         Real_Images : Tensor :=
           Random ((Batch_Size, 1, 8, 8)) * 2.0 + (-1.0);
         Fake_Images : Tensor := Generator.Forward (Noise);
         Real_Loss : Tensor;
         Fake_Loss : Tensor;
         D_Loss : Tensor;
         G_Loss : Tensor;
      begin
         Discriminator_Adam.Zero_Grad;
         Real_Loss := Bce_Loss
           (Discriminator.Forward (Real_Images), Real_Labels);
         Fake_Loss := Bce_Loss
           (Discriminator.Forward (Fake_Images.Detach), Fake_Labels);
         D_Loss := Real_Loss + Fake_Loss;
         D_Loss.Backward;
         Discriminator_Adam.Step;

         Generator_Adam.Zero_Grad;
         Fake_Images := Generator.Forward (Noise);
         G_Loss := Bce_Loss
           (Discriminator.Forward (Fake_Images), Real_Labels);
         G_Loss.Backward;
         Generator_Adam.Step;

         Put ("Step" & Step_Number'Image & ", discriminator loss: ");
         Put (D_Loss.Scalar, 1, 5, 0);
         Put (", generator loss: ");
         Put (G_Loss.Scalar, 1, 5, 0);
         New_Line;

         if Step_Number = 1 then
            Put_Line ("Generated image batch shape: [" &
                        Fake_Images.Size (0)'Image & "," &
                        Fake_Images.Size (1)'Image & "," &
                        Fake_Images.Size (2)'Image & "," &
                        Fake_Images.Size (3)'Image & "]");
         end if;
      end;
   end loop;

   Put_Line ("DCGAN component training smoke test completed.");
end DCGAN_Components;
