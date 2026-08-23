with Ada.Text_IO; use Ada.Text_IO;

with Torch;                 use Torch;
with Torch.NN;              use Torch.NN;
with Torch.Tensor_IO;       use Torch.Tensor_IO;
with Torch.Tensor_Wrappers; use Torch.Tensor_Wrappers;

procedure Try_Conv1d_Forward is
   Layer : Conv1d := Make_Conv1d (1, 2, Kernel_Size => 3);
   Input : Tensor :=
     Make_Tensor_From_Float_Array
       ((0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0));
   Output : Tensor;
begin
   Input := Input.View ((1, 1, 8));
   Output := Layer.Forward (Input);
   Put_Line ("Input shape:  [1, 1, 8]");
   Put_Line ("Output shape: [" & Output.Size (0)'Image & "," &
               Output.Size (1)'Image & "," & Output.Size (2)'Image & "]");
   Put_Line ("Output values:");
   Put (Output);
end Try_Conv1d_Forward;
