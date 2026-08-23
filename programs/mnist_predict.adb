with Ada.Command_Line; use Ada.Command_Line;
with Ada.Long_Float_Text_IO; use Ada.Long_Float_Text_IO;
with Ada.Numerics.Long_Elementary_Functions;
with Ada.Text_IO;      use Ada.Text_IO;

with Torch;              use Torch;
with Torch.Images;       use Torch.Images;
with Torch.Models.MNIST;
with Torch.NN;           use Torch.NN;

procedure MNIST_Predict is
begin
   if Argument_Count < 2 then
      Put_Line
        (Standard_Error,
         "Usage: mnist_predict MODEL.pt IMAGE.(png|jpg) [--no-auto-invert]");
      Set_Exit_Status (Failure);
      return;
   end if;

   declare
      Model_Path  : constant String := Argument (1);
      Image_Path  : constant String := Argument (2);
      Auto_Invert : constant Boolean :=
        not (Argument_Count > 2 and then Argument (3) = "--no-auto-invert");

      Model      : Torch.Models.MNIST.Net_Type;
      Input      : Tensor := Load_MNIST_Image (Image_Path, Auto_Invert);
      Output     : Tensor;
      Prediction : Tensor;
      No_Grad    : No_Grad_Guard;
   begin
      Model.Load (Model_Path);
      Model.Eval;
      Output := Model.Forward (Input);
      Prediction := Output.Arg_Max (1);

      declare
         Digit     : constant Int64_T := Scalar (Prediction);
         Log_Score : constant Long_Float := Get_Float64 (Output, (0, Digit));
         Confidence : constant Long_Float :=
           100.0 * Ada.Numerics.Long_Elementary_Functions.Exp (Log_Score);
      begin
         Put_Line ("Image: " & Image_Path);
         Put_Line ("Predicted digit:" & Digit'Image);
         Put ("Confidence: ");
         Put (Confidence, Fore => 1, Aft => 2, Exp => 0);
         Put_Line ("%");
      end;
   end;
end MNIST_Predict;
