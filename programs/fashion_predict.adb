with Ada.Command_Line; use Ada.Command_Line;
with Ada.Long_Float_Text_IO; use Ada.Long_Float_Text_IO;
with Ada.Numerics.Long_Elementary_Functions;
with Ada.Text_IO; use Ada.Text_IO;

with Torch; use Torch;
with Torch.Images; use Torch.Images;
with Torch.Models.MNIST;
with Torch.NN; use Torch.NN;

procedure Fashion_Predict is
   function Class_Name (Index : Int64_T) return String is
     (case Index is
         when 0 => "T-shirt/top",
         when 1 => "Trouser",
         when 2 => "Pullover",
         when 3 => "Dress",
         when 4 => "Coat",
         when 5 => "Sandal",
         when 6 => "Shirt",
         when 7 => "Sneaker",
         when 8 => "Bag",
         when 9 => "Ankle boot",
         when others => "unknown");
begin
   if Argument_Count < 2 then
      Put_Line
        (Standard_Error,
         "Usage: fashion_predict MODEL.pt IMAGE.(png|jpg) " &
         "[--no-auto-invert]");
      Set_Exit_Status (Failure);
      return;
   end if;

   declare
      Model_Path  : constant String := Argument (1);
      Image_Path  : constant String := Argument (2);
      Auto_Invert : constant Boolean :=
        not (Argument_Count > 2 and then Argument (3) = "--no-auto-invert");

      Model : Torch.Models.MNIST.Net_Type;
      Input : Tensor := Load_Grayscale_28x28_Image
        (Image_Path, Auto_Invert, Mean => 0.2860, Deviation => 0.3530);
      Output     : Tensor;
      Prediction : Tensor;
      No_Grad    : No_Grad_Guard;
   begin
      Model.Load (Model_Path);
      Model.Eval;
      Output := Model.Forward (Input);
      Prediction := Output.Arg_Max (1);

      declare
         Class_Index : constant Int64_T := Scalar (Prediction);
         Log_Score   : constant Long_Float :=
           Get_Float64 (Output, (0, Class_Index));
         Confidence  : constant Long_Float :=
           100.0 * Ada.Numerics.Long_Elementary_Functions.Exp (Log_Score);
      begin
         Put_Line ("Image: " & Image_Path);
         Put_Line ("Predicted class:" & Class_Index'Image & " (" &
                     Class_Name (Class_Index) & ")");
         Put ("Confidence: ");
         Put (Confidence, Fore => 1, Aft => 2, Exp => 0);
         Put_Line ("%");
         Put_Line
           ("Note: this model is intended for centered 28x28 Fashion-MNIST " &
            "style images.");
      end;
   end;
end Fashion_Predict;
