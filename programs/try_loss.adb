pragma Ada_2022;

with Ada.Text_Io; use Ada.Text_Io;

with Torch; use Torch;
with Torch.NN; use Torch.NN; -- Needed at the moment to link with 'call_ada_forward_method'.

with Torch.Tensor_Wrappers; use Torch.Tensor_Wrappers;

with Torch.Tensor_Io; use Torch.Tensor_Io;

with GNAT.Source_Info;

procedure Try_Loss is
   use type C_Float;
   
   function Entity return String renames GNAT.Source_Info.Enclosing_Entity;
   
begin
   Put_Line ("This is """ & Entity & """");
   
   Torch.Manual_Seed (1);
   
   declare
      --  Three samples, each containing a score for four possible classes.
      Scores : Tensor := Make_Tensor_From_Float_Array
        ((2.0, 1.0, 0.0, -1.0,
          0.1, 0.2, 3.0,  0.4,
          0.1, 2.0, 0.3,  0.4)).View ((3, 4));
      Labels : Tensor := Make_Tensor_From_Int64_Array ((0, 2, 1));
      Log_Probabilities : Tensor := Torch.Log_Softmax (Scores, Dim => 1);
   begin
      Put_Line ("Scores shape: [3 samples, 4 classes]");
      Put (Scores);
      New_Line;
      
      Put_Line ("Correct class labels: [0, 2, 1]");
      Put (Labels);
      New_Line;
      
      declare
         Loss : Tensor := Torch.Nll_Loss (Log_Probabilities, Labels);
      begin
         Put_Line ("NLL loss (lower is better):");
         Put (Loss);
         New_Line;
      end;
   end;
   
end;
