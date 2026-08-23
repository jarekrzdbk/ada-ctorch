with Torch.NN;

package Torch.Models.DCGAN_MNIST is

   Latent_Size : constant Int64_T := 32;

   --  Turns random [batch, Latent_Size, 1, 1] noise into 28x28 images whose
   --  values are in [-1, 1].
   type Generator_Type is new Torch.NN.Module with private;
   overriding procedure Initialize (N : in out Generator_Type);
   overriding function Forward
     (Self : in out Generator_Type; X : Tensor) return Tensor;

   --  Returns one probability per 28x28 input image: close to 1 means the
   --  discriminator considers it real, close to 0 means generated.
   type Discriminator_Type is new Torch.NN.Module with private;
   overriding procedure Initialize (N : in out Discriminator_Type);
   overriding function Forward
     (Self : in out Discriminator_Type; X : Tensor) return Tensor;

private

   type Generator_Type is new Torch.NN.Module with record
      Grow_1 : Torch.NN.Conv_Transpose2d :=
        Torch.NN.Make_Conv_Transpose2d
          (Latent_Size, 64, Kernel_Size => 7, Bias => False);
      Norm_1 : Torch.NN.Batch_Norm2d := Torch.NN.Make_Batch_Norm2d (64);
      Grow_2 : Torch.NN.Conv_Transpose2d :=
        Torch.NN.Make_Conv_Transpose2d
          (64, 32, Kernel_Size => 4, Stride => 2, Padding => 1,
           Bias => False);
      Norm_2 : Torch.NN.Batch_Norm2d := Torch.NN.Make_Batch_Norm2d (32);
      Grow_3 : Torch.NN.Conv_Transpose2d :=
        Torch.NN.Make_Conv_Transpose2d
          (32, 1, Kernel_Size => 4, Stride => 2, Padding => 1,
           Bias => False);
   end record;

   type Discriminator_Type is new Torch.NN.Module with record
      Conv_1 : Torch.NN.Conv2d := Torch.NN.Make_Conv2d
        (Torch.NN.Make_Conv2d_Options
           (1, 32, Kernel_Size => 4, Stride => 2, Padding => 1,
            Bias => False));
      Conv_2 : Torch.NN.Conv2d := Torch.NN.Make_Conv2d
        (Torch.NN.Make_Conv2d_Options
           (32, 64, Kernel_Size => 4, Stride => 2, Padding => 1,
            Bias => False));
      Norm_2 : Torch.NN.Batch_Norm2d := Torch.NN.Make_Batch_Norm2d (64);
      Conv_3 : Torch.NN.Conv2d := Torch.NN.Make_Conv2d
        (Torch.NN.Make_Conv2d_Options
           (64, 1, Kernel_Size => 7, Bias => False));
   end record;

end Torch.Models.DCGAN_MNIST;
