package Torch.Images is

   -- Decode a PNG or JPEG, convert it to grayscale, isolate and center the
   -- visible digit, resize it to MNIST's 28x28 layout, and normalize it.
   -- The result has shape [1, 1, 28, 28].  Auto_Invert handles the common
   -- case of a dark digit drawn on a light background.
   function Load_MNIST_Image
     (File_Name   : String;
      Auto_Invert : Boolean := True;
      Mean        : Long_Float := 0.1307;
      Deviation   : Long_Float := 0.3081) return Tensor;

   --  Decode a complete PNG/JPEG frame, convert it to grayscale, resize it
   --  directly to 28x28, and normalize it without digit-specific cropping or
   --  center-of-mass movement.  This matches Fashion-MNIST-style inputs.
   function Load_Grayscale_28x28_Image
     (File_Name   : String;
      Auto_Invert : Boolean := True;
      Mean        : Long_Float := 0.0;
      Deviation   : Long_Float := 1.0) return Tensor;

   --  Save a [batch, 1, height, width] tensor as one grayscale PNG grid.
   --  Values are expected in the common generator range [-1, 1].
   procedure Save_Grayscale_Grid
     (Images    : Tensor;
      File_Name : String;
      Columns   : Positive := 4;
      Padding   : Natural := 2);

end Torch.Images;
