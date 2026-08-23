with Ada.Command_Line; use Ada.Command_Line;
with Ada.Text_IO;      use Ada.Text_IO;

with Torch;              use Torch;
with Torch.Models.MNIST;
with Torch.NN;           use Torch.NN;

procedure Try_Model_IO is
   Model_Path : constant String :=
     (if Argument_Count > 0 then Argument (1) else "mnist-model-test.pt");

   Original : Torch.Models.MNIST.Net_Type;
   Restored : Torch.Models.MNIST.Net_Type;
begin
   Original.Eval;
   Restored.Eval;

   declare
      Input           : Tensor := Make_Random_Tensor ((1, 1, 28, 28));
      Original_Output : Tensor := Original.Forward (Input);
      Restored_Output : Tensor;
      Matching_Values : Int64_T;
   begin
      Original.Save (Model_Path);
      Restored.Load (Model_Path);
      Restored_Output := Restored.Forward (Input);
      Matching_Values := Scalar (Original_Output.Eq (Restored_Output).Sum);

      if Matching_Values /= Original_Output.Numel then
         raise Program_Error with "restored model output does not match";
      end if;

      Put_Line
        ("Model save/load round trip succeeded; all" &
         Matching_Values'Image & " output values match.");
      Put_Line ("Archive: " & Model_Path);
   end;
end Try_Model_IO;
