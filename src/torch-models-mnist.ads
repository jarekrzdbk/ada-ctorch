with Torch.NN;

package Torch.Models.MNIST is

   -- The convolutional network used by the official LibTorch MNIST example.
   -- Keeping it in a shared package guarantees that training and prediction
   -- construct the same registered module hierarchy before save/load.
   type Net_Type is new Torch.NN.Module with private;

   overriding procedure Initialize (N : in out Net_Type);

   overriding function Forward
     (Self : in out Net_Type;
      X    : Tensor) return Tensor;

private

   type Net_Type is new Torch.NN.Module with record
      Conv1   : Torch.NN.Conv2d := Torch.NN.Make_Conv2d (1, 10, 5);
      Conv2   : Torch.NN.Conv2d := Torch.NN.Make_Conv2d (10, 20, 5);
      Dropout : Torch.NN.Dropout2d;
      Fc1     : Torch.NN.Linear := Torch.NN.Make_Linear (320, 50);
      Fc2     : Torch.NN.Linear := Torch.NN.Make_Linear (50, 10);
   end record;

end Torch.Models.MNIST;
