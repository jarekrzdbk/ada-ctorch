with Torch.NN; use Torch.NN;

package body Torch.Models.DCGAN_MNIST is

   overriding procedure Initialize (N : in out Generator_Type) is
   begin
      Initialize (Torch.NN.Module (N));
      N.Register_Module ("Grow1", N.Grow_1);
      N.Register_Module ("Norm1", N.Norm_1);
      N.Register_Module ("Grow2", N.Grow_2);
      N.Register_Module ("Norm2", N.Norm_2);
      N.Register_Module ("Grow3", N.Grow_3);
   end Initialize;

   overriding function Forward
     (Self : in out Generator_Type; X : Tensor) return Tensor
   is
      Y : Tensor := Relu (Self.Norm_1.Forward (Self.Grow_1.Forward (X)));
   begin
      Y := Relu (Self.Norm_2.Forward (Self.Grow_2.Forward (Y)));
      return Tanh (Self.Grow_3.Forward (Y));
   end Forward;

   overriding procedure Initialize (N : in out Discriminator_Type) is
   begin
      Initialize (Torch.NN.Module (N));
      N.Register_Module ("Conv1", N.Conv_1);
      N.Register_Module ("Conv2", N.Conv_2);
      N.Register_Module ("Norm2", N.Norm_2);
      N.Register_Module ("Conv3", N.Conv_3);
   end Initialize;

   overriding function Forward
     (Self : in out Discriminator_Type; X : Tensor) return Tensor
   is
      Y : Tensor := Leaky_Relu (Self.Conv_1.Forward (X), 0.2);
   begin
      Y := Leaky_Relu (Self.Norm_2.Forward (Self.Conv_2.Forward (Y)), 0.2);
      return Sigmoid (Self.Conv_3.Forward (Y)).View ((-1, 1));
   end Forward;

end Torch.Models.DCGAN_MNIST;
