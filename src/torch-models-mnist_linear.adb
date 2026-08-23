with Torch.NN; use Torch.NN;

package body Torch.Models.MNIST_Linear is

   overriding procedure Initialize (N : in out Net_Type) is
   begin
      Initialize (Torch.NN.Module (N));
      N.Register_Module ("Fc1", N.Fc1);
      N.Register_Module ("Fc2", N.Fc2);
   end Initialize;

   overriding function Forward
     (Self : in out Net_Type;
      X    : Tensor) return Tensor
   is
      Y : Tensor := X.View ((-1, 28 * 28));
   begin
      Y := Relu (Self.Fc1.Forward (Y));
      Y := Dropout (Y, 0.2, Is_Training => Self.Is_Training);
      Y := Self.Fc2.Forward (Y);
      return Log_Softmax (Y, Dim => 1);
   end Forward;

end Torch.Models.MNIST_Linear;
