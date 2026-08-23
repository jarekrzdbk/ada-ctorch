with Ada.Command_Line;       use Ada.Command_Line;
with Ada.Long_Float_Text_IO; use Ada.Long_Float_Text_IO;
with Ada.Long_Integer_Text_IO;
with Ada.Text_IO;            use Ada.Text_IO;

with Torch; use Torch;
with Torch.Datasets;         use Torch.Datasets;
with Torch.Datasets.Loaders; use Torch.Datasets.Loaders;
with Torch.Datasets.MNIST;   use Torch.Datasets.MNIST;
with Torch.Models.MNIST;
with Torch.NN;               use Torch.NN;

procedure MNIST_Evaluate is
   type Confusion_Matrix_Type is
     array (Int64_T range 0 .. 9, Int64_T range 0 .. 9) of UInt64_T;

   Model_Path : constant String :=
     (if Argument_Count > 0 then Argument (1) else "mnist-model.pt");
   Data_Path : constant String :=
     (if Argument_Count > 1 then Argument (2) else "data/");
   Show_Count : constant Int64_T :=
     (if Argument_Count > 2 then Int64_T'Value (Argument (3)) else 20);

   Model : Torch.Models.MNIST.Net_Type;
   Test_Dataset : Dataset := Make_Stacked
     (Make_Normalised
        (Make_MNIST (Data_Path, Mode => Test), 0.1307, 0.3081));
   Loader : Data_Loader_Type :=
     Make_Data_Loader (Test_Dataset, 1_000, Mode => Sequential);
   Confusion : Confusion_Matrix_Type := (others => (others => 0));
   Correct : UInt64_T := 0;
   Seen : UInt64_T := 0;
   Loss_Total : Long_Float := 0.0;
   No_Grad : No_Grad_Guard;
begin
   Model.Load (Model_Path);
   Model.Eval;

   Put_Line ("Loaded model: " & Model_Path);
   Put_Line ("First predictions (expected -> predicted):");

   for Batch of Loader loop
      declare
         Output : Tensor := Model.Forward (Batch.Data);
         Predicted : Tensor := Output.Arg_Max (1);
         Batch_Size : constant Int64_T := Batch.Data.Size (0);
         Batch_Loss : constant Float := Nll_Loss_Sum (Output, Batch.Target);
      begin
         Loss_Total := Loss_Total + Long_Float (Batch_Loss);

         for Index in 0 .. Batch_Size - 1 loop
            declare
               Expected : constant Int64_T :=
                 Get_Int64 (Batch.Target, (0 => Index));
               Guess : constant Int64_T :=
                 Get_Int64 (Predicted, (0 => Index));
            begin
               Confusion (Expected, Guess) := Confusion (Expected, Guess) + 1;
               if Expected = Guess then
                  Correct := Correct + 1;
               end if;
               if Int64_T (Seen) < Show_Count then
                  Put_Line
                    ("  image" & Seen'Image & ":" & Expected'Image &
                     " ->" & Guess'Image &
                     (if Expected = Guess then "  correct" else "  WRONG"));
               end if;
               Seen := Seen + 1;
            end;
         end loop;
      end;
   end loop;

   New_Line;
   Put_Line ("Confusion matrix: rows are expected digits; columns are predictions.");
   Put ("        ");
   for Guess in 0 .. 9 loop
      Ada.Long_Integer_Text_IO.Put (Long_Integer (Guess), Width => 6);
   end loop;
   New_Line;
   for Expected in Int64_T range 0 .. 9 loop
      Put ("digit" & Expected'Image & " ");
      for Guess in Int64_T range 0 .. 9 loop
         Ada.Long_Integer_Text_IO.Put
           (Long_Integer (Confusion (Expected, Guess)), Width => 6);
      end loop;
      New_Line;
   end loop;

   New_Line;
   Put ("Average loss: ");
   Put (Loss_Total / Long_Float (Seen), Fore => 1, Aft => 4, Exp => 0);
   New_Line;
   Put_Line ("Correct:" & Correct'Image & " /" & Seen'Image);
   Put ("Accuracy: ");
   Put
     (100.0 * Long_Float (Correct) / Long_Float (Seen),
      Fore => 1, Aft => 2, Exp => 0);
   Put_Line ("%");
end MNIST_Evaluate;
