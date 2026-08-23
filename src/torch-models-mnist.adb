with Torch.NN; use Torch.NN;

package body Torch.Models.MNIST is

   overriding procedure Initialize (N : in out Net_Type) is
   begin
      Initialize (Torch.NN.Module (N));
      N.Register_Module ("Conv1", N.Conv1);
      N.Register_Module ("Conv2", N.Conv2);
      N.Register_Module ("Drop", N.Dropout);
      N.Register_Module ("Fc1", N.Fc1);
      N.Register_Module ("Fc2", N.Fc2);
   end Initialize;

   overriding function Forward
     (Self : in out Net_Type;
      X    : Tensor) return Tensor
   is
      Y : Tensor := X;
   begin
      Y := Relu (Max_Pool2d (Self.Conv1.Forward (Y), 2));
      Y := Relu
        (Max_Pool2d (Self.Dropout.Forward (Self.Conv2.Forward (Y)), 2));
      Y := Y.View ((-1, 320));
      Y := Relu (Self.Fc1.Forward (Y));
      Y := Dropout (Y, 0.5, Is_Training => Self.Is_Training);
      Y := Self.Fc2.Forward (Y);
      return Log_Softmax (Y, Dim => 1);
   end Forward;

end Torch.Models.MNIST;
