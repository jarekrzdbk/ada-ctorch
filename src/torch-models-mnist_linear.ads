with Torch.NN;

package Torch.Models.MNIST_Linear is

   --  A deliberately simple digit classifier.  It flattens all 28 x 28
   --  pixels and uses only two fully connected (Linear) layers.
   type Net_Type is new Torch.NN.Module with private;

   overriding procedure Initialize (N : in out Net_Type);

   overriding function Forward
     (Self : in out Net_Type;
      X    : Tensor) return Tensor;

private

   type Net_Type is new Torch.NN.Module with record
      Fc1 : Torch.NN.Linear := Torch.NN.Make_Linear (28 * 28, 128);
      Fc2 : Torch.NN.Linear := Torch.NN.Make_Linear (128, 10);
   end record;

end Torch.Models.MNIST_Linear;
